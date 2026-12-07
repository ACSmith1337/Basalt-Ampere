# stdbench — standard Basalt engine benchmark (fork: PEER_AMPERE / sm_86 peers)

One harness for every code change, config and hardware combination, measured
identically. `stdbench.py LABEL PORT GPUS [SHARE]` launches the fork engine
(CUDA_VISIBLE_DEVICES narrows the view; --gpu counts within it), waits for real
readiness (metrics version non-null), then runs:

- correctness gate: temperature-0 determinism (3x, sha256-compared) + a strict-JSON parse
- speed: 3x 320-token + 1x 1000-token, measured client-side (usage/wall) AND from the
  engine's own "done" lines (log_tg_*), which are the decode truth
- per-GPU util/mem sampled at 1 Hz

Writes `stdbench-<label>.json` under the log dir and kills the whole engine tree before
returning. `bench-matrix.sh` runs every combination this host can build and appends a
negative test (an sm_86 card as main must be refused).

Paths are configurable via env vars (`BASALT_BIN`, `BASALT_PY`, `BASALT_CFG_MULTI`,
`BASALT_CFG_SOLO`, `BASALT_LOGDIR`); see the top of `stdbench.py`. Configs (host-specific — point the env vars at your own):
- std.json       multi-card: gpu-mode peer, port 18083
- std-solo.json  single card: no gpu-mode, port 18083
