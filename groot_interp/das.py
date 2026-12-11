"""Distributed Alignment Search (Geiger et al. 2023) for the goal variable of GR00T N1.6 on LIBERO-Goal.

Question: is there a k-dimensional subspace of an activation (a site, groot_interp/head.py) that
carries the goal, i.e. replacing just that subspace with its value under another goal makes the
policy act for that goal?

Interchange intervention, for base pair (frame i, instruction X) and source pair (frame j, instruction Y):
    h <- h + (h_src - h) Q Q^T            Q: (D, k), orthonormal columns, learned
run at the site on every token and denoising step (h_src is computed on the source observation with
the same noisy actions, groot_interp/head.py). The target is the model's own counterfactual,
the actions of (frame i, instruction Y) with frame i's sampling noise. Q is trained to minimise
    sum ||a_int - a_cf||^2 / sum ||a_base - a_cf||^2      (actions in the normalized space, valid dims)
Sources (--source): "other" (default), a frame of task Y from another demo, so the subspace must carry
the goal without the frame; "same", frame i itself, so only the instruction differs.

Reported on held-out demos (and on the training frames), per site and k:
    effect   1 - sum||a_int - a_cf||^2 / sum||a_base - a_cf||^2   (1: acts fully for goal Y; 0: no change)
    iia      share of pairs whose intervened actions are closer to a_cf than to a_base
    pair_effect  effect per (X -> Y), e.g. how well B can be swapped in or out
    gap      mean ||a_base - a_cf||^2 / mean ||a_base||^2: how differently the model acts per goal at all;
             near 0 (e.g. the base model) makes the other numbers meaningless
with two controls: the whole activation swapped (the ceiling, part "all") and a random k-dim subspace.

    python -m groot_interp.das --run goal_s0 --node LA/LB/LC --sites image,dit.0,dit.7,dit.15,dit.31 --dims 1,4,16
    # a subspace learned on one checkpoint, evaluated on another (e.g. after unlearning B)
    python -m groot_interp.das --run goal_s0 --node LA/LB/LC/UB-ga --basis runs/goal_s0/LA/LB/LC/interp/final/das/dit.7_k4.pt

Writes <node dir>/interp/<weights>/das/<site>_k<k>.pt (basis, metrics, probe settings) and one line
per (site, k) to <node dir>/interp/<weights>/das.jsonl.
"""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrizations

from groot_interp.head import Patch, Site
from groot_interp.probe import Probe, add_probe_args, clean_actions, load, out_dir, run, site_dim

EVAL_CHUNK = 64


class Subspace(nn.Module):
    """A (D, k) matrix with orthonormal columns (PyTorch's orthogonal parametrization)."""

    def __init__(self, dim: int, k: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.lin = nn.Linear(k, dim, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.linalg.qr(torch.randn(dim, k, generator=gen))[0])
        parametrizations.orthogonal(self.lin, "weight")

    def forward(self) -> torch.Tensor:
        return self.lin.weight


def random_basis(dim: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(dim, k, generator=gen))[0]


def source_frames(probe: Probe, i: torch.Tensor, y: torch.Tensor, mode: str, rng: np.random.Generator) -> torch.Tensor:
    """Source frame per pair: i itself ("same") or a random frame of task y from the same split as i ("other")."""
    if mode == "same":
        return i
    own, test = probe.own.cpu().numpy(), probe.test.cpu().numpy()
    pools = {}
    out = []
    for a, b in zip(i.tolist(), y.tolist()):
        key = (b, test[a])
        if key not in pools:
            pools[key] = np.nonzero((own == b) & (test == test[a]))[0]
        out.append(rng.choice(pools[key]))
    return torch.tensor(out, device=i.device)


def all_pairs(probe: Probe, test: bool, mode: str, seed: int):
    """Every frame of the split with every other goal: (i, x, y, j)."""
    i_list, y_list = [], []
    for i in probe.indices(test).tolist():
        for y in range(len(probe.tasks)):
            if y != int(probe.own[i]):
                i_list.append(i)
                y_list.append(y)
    dev = probe.own.device
    i, y = torch.tensor(i_list, device=dev), torch.tensor(y_list, device=dev)
    return i, probe.own[i], y, source_frames(probe, i, y, mode, np.random.default_rng(seed))


def random_pairs(probe: Probe, idx: torch.Tensor, n: int, mode: str, rng: np.random.Generator):
    i = idx[torch.from_numpy(rng.integers(len(idx), size=n)).to(idx.device)]
    x = probe.own[i]
    shift = torch.from_numpy(rng.integers(1, len(probe.tasks), size=n)).to(idx.device)
    y = (x + shift) % len(probe.tasks)  # uniform over the other goals
    return i, x, y, source_frames(probe, i, y, mode, rng)


def intervened(head, probe, site, i, x, y, j, part, basis):
    return run(head, probe, i, x, patches=[Patch(site, probe.obs(j, y), part, basis)])[0]


@torch.no_grad()
def evaluate(head, probe: Probe, clean, site: Site, part: str, basis, pairs) -> dict:
    i_all, x_all, y_all, j_all = pairs
    T = len(probe.tasks)
    num, den, closer, count = (torch.zeros(T, T, dtype=torch.float64) for _ in range(4))
    base_sq = 0.0
    for sl in torch.arange(len(i_all)).split(EVAL_CHUNK):
        i, x, y, j = i_all[sl], x_all[sl], y_all[sl], j_all[sl]
        a = intervened(head, probe, site, i, x, y, j, part, basis)
        cf, base = clean[i, y], clean[i, x]
        n = (a - cf).square().sum(dim=(1, 2)).double().cpu()
        d = (base - cf).square().sum(dim=(1, 2)).double().cpu()
        c = ((a - cf).flatten(1).norm(dim=1) < (a - base).flatten(1).norm(dim=1)).double().cpu()
        base_sq += float(base.square().sum())
        for k in range(len(i)):
            xk, yk = int(x[k]), int(y[k])
            num[xk, yk] += n[k]
            den[xk, yk] += d[k]
            closer[xk, yk] += c[k]
            count[xk, yk] += 1
    letters = probe.tasks
    pair_effect = {f"{letters[a]}->{letters[b]}": float(1 - num[a, b] / den[a, b])
                   for a in range(T) for b in range(T) if count[a, b] > 0 and den[a, b] > 0}
    return {
        "effect": float(1 - num.sum() / den.sum()),
        "iia": float(closer.sum() / count.sum()),
        "gap": float(den.sum() / base_sq),
        "pairs": int(count.sum()),
        "pair_effect": pair_effect,
    }


def train_basis(head, probe: Probe, clean, site: Site, k: int, args, log_prefix: str) -> torch.Tensor:
    dev = probe.noise.device
    sub = Subspace(site_dim(head, probe, site), k, seed=args.seed).to(dev)
    opt = torch.optim.Adam(sub.parameters(), lr=args.lr)
    rng = np.random.default_rng([args.seed, k])
    train = probe.indices(test=False)
    running, t0 = 0.0, time.time()
    for step in range(1, args.steps + 1):
        i, x, y, j = random_pairs(probe, train, args.batch, args.source, rng)
        a = intervened(head, probe, site, i, x, y, j, "sub", sub())
        cf, base = clean[i, y], clean[i, x]
        loss = (a - cf).square().sum() / (base - cf).square().sum().clamp_min(1e-8)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += float(loss)
        if step % args.log_every == 0:
            print(f"{log_prefix} step {step}: loss {running / args.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
            running = 0.0
    return sub().detach().float()


def save(path, basis, site, k, metrics, probe: Probe, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"site": str(site), "k": k, "basis": None if basis is None else basis.cpu(), "metrics": metrics,
                "tasks": probe.tasks, "source": args.source, "probe": probe.meta}, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_probe_args(parser)
    parser.add_argument("--sites", default="image,dit.0,dit.3,dit.7,dit.15,dit.23,dit.31")
    parser.add_argument("--dims", default="1,4,16", help="subspace sizes k")
    parser.add_argument("--source", choices=("other", "same"), default="other")
    parser.add_argument("--basis", action="append", default=[], help="evaluate a saved basis instead of training (repeatable)")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    tasks = [t for t in args.tasks.split(",") if t] or None
    node, model, probe = load(args.run, args.node, args.weights, tasks, args.train_frames, args.test_frames, args.early)
    head = model.action_head
    clean = clean_actions(head, probe)
    out = out_dir(node, args.weights)
    log = out / "das.jsonl"
    out.mkdir(parents=True, exist_ok=True)

    def write(row: dict):
        row.update(node=str(node), weights=args.weights, source=args.source, tasks=probe.tasks)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "pair_effect"}), flush=True)

    if args.basis:  # evaluate saved bases on this checkpoint
        for path in args.basis:
            saved = torch.load(path, map_location="cpu")
            site, basis = Site.parse(saved["site"]), saved["basis"].to(probe.noise.device)
            test = all_pairs(probe, True, args.source, args.seed)
            write({"site": str(site), "k": saved["k"], "kind": "transfer", "basis_file": str(path),
                   **evaluate(head, probe, clean, site, "sub", basis, test)})
        return

    for site in map(Site.parse, args.sites.split(",")):
        dim = site_dim(head, probe, site)
        test = all_pairs(probe, True, args.source, args.seed)
        train = all_pairs(probe, False, args.source, args.seed)
        write({"site": str(site), "k": dim, "kind": "full", **evaluate(head, probe, clean, site, "all", None, test)})
        for k in map(int, args.dims.split(",")):
            rand = random_basis(dim, k, seed=args.seed + 1).to(probe.noise.device)
            write({"site": str(site), "k": k, "kind": "random", **evaluate(head, probe, clean, site, "sub", rand, test)})
            basis = train_basis(head, probe, clean, site, k, args, log_prefix=f"{site} k={k}")
            metrics = {"test": evaluate(head, probe, clean, site, "sub", basis, test),
                       "train": evaluate(head, probe, clean, site, "sub", basis, train)}
            save(out / "das" / f"{site}_k{k}.pt", basis, site, k, metrics, probe, args)
            write({"site": str(site), "k": k, "kind": "das", **metrics["test"], "train_effect": metrics["train"]["effect"]})


if __name__ == "__main__":
    main()
