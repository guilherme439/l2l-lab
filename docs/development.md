# Development

Everything here needs the editable install with the `dev` group (see [Installation](install.md)), and runs from the repo root.

## Tests

```bash
python -m pytest
```

The perfect player's tests are skipped unless `L2L_CONNECT_FOUR_SOLVER` is set (see [Connect four solver](install.md#connect-four-solver)).

### The longer test

```bash
python -m pytest -m profiling
```

It trains on connect four, once with alphazoo and once with PPO, under the profiler, and checks that each training reaches its last iteration and that its processes were profiled. It is slow, well over 15 minutes on 4 cores, so it is left out of `python -m pytest`, and run rarely: after a big change, since some bugs only show once a training has gone on for a while.

Its profiles go to a temporary folder that pytest prints when the test fails.

## Profiling

```bash
l2l-lab train --config <path> --profile
```

`--profile` works for `test` too. It runs the command under [py-spy](https://github.com/benfred/py-spy), together with every process the run starts, such as the workers that play the games, whichever backend trains. Each run writes to a folder of its own, `profiling/<date>_<time>/`:

| File | Holds |
|---|---|
| `main.speedscope.json` | the process that runs the command |
| `<group>.speedscope.json` | a process of its own kind, such as `IpcInferenceReplica` |
| `<group>_<i>.speedscope.json` | one of several processes of the same kind, such as `Gamer_0` |
| `<group>_all.speedscope.json` | all the processes of that kind together, with the threads of the same name merged |
| `summary.txt` | how long the run took, and which process went into each file, with how long its threads were busy, added up |

A Ray worker is named after the actor or task it runs, such as `Gamer`, `Reanalyser` or `MultiAgentEnvRunner`. A worker that Ray started but never used is `IDLE`, and Ray's own processes are named after their program, such as `dashboard`.

Open the files at [speedscope.app](https://www.speedscope.app/).

Ctrl+C stops the run as it would without `--profile`, and the profile covers its shutdown too. py-spy pauses each process for every sample it takes, so a profiled run is slower than usual: a small training took about twice as long.
