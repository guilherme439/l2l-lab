# Development

Everything here needs the editable install with the `dev` group (see [Installation](install.md)), and runs from the repo root.

## Tests

```bash
python -m pytest
```

### The longer test

```bash
python -m pytest -m profiling
```

It trains on connect four, once with alphazoo and once with PPO, under the profiler (about 15 minutes in all on 4 cores), and checks that each training reaches its last iteration and that its processes were profiled. Run it after a big change: some bugs only show once a training has gone on for a while. It is left out of `python -m pytest`.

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

Ctrl+C stops the run as it would without `--profile`, and the profile covers its shutdown too. py-spy reads the processes without pausing them, which keeps the run close to its usual speed, at the cost of an occasional stack that mixes two moments.
