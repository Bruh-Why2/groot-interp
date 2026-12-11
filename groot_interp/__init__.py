"""Causal analyses of how GR00T N1.6 represents and uses the goal on LIBERO-Goal.

    head.py   the action head run on cached VL features, with activation patching at a site
              (image / text VL tokens, DiT residual stream or attention update), at every denoising step
    probe.py  the probe set: frames of each task x every task's instruction, VLM output cached once,
              checked against GR00T's own get_action
    das.py    Distributed Alignment Search: a learned k-dim subspace that carries the goal
    scrub.py  causal scrubbing: score hypotheses "this activation depends only on the frame / the goal"

All tools are GPU jobs in the main environment: python -m groot_interp.das|scrub --run ... --node ...
Results go to <node dir>/interp/<weights>/.
"""
