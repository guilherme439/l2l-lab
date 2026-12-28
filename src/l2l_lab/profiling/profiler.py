import logging
import shutil
import signal
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from types import FrameType
from typing import Optional

import psutil

from l2l_lab.profiling.process_titles import ProcessTitles
from l2l_lab.profiling.speedscope import SpeedscopeRecording

logger = logging.getLogger("l2l_lab")

_MAIN_GROUP = "main"
_IDLE_GROUP = "IDLE"
_UNKNOWN_GROUP = "unknown"
_RAY_TITLE_PREFIX = "ray::"
_SUMMARY_TITLE_LENGTH = 120


class Profiler:
    """Runs a command under py-spy, profiling it and every process it starts, such as
    the workers of whichever backend trains.

    py-spy starts the command itself, which lets it read every process in the tree without
    any extra ptrace permission. The command runs in a session of its own, and SIGINT and
    SIGTERM sent to this process are passed on to it, so Ctrl+C stops it as gracefully as
    it would without the profiler, and its shutdown is profiled too.

    When the command ends, the recording is split by process into `output_dir`:

    - `main.speedscope.json`: the command's own process
    - `{group}.speedscope.json`, or `{group}_{i}.speedscope.json` when a group has several
      processes: every other process, grouped by what it runs. A Ray worker belongs to the
      actor or task it runs (`ray::Gamer.play_forever` is in `Gamer`), and any other
      process to its script or program.
    - `{group}_all.speedscope.json`: for each group with several processes, all of them
      in one file, with the threads that share a name merged
    - `summary.txt`: the run time, and which process went into each file
    """

    _SAMPLE_RATE_HZ = 100

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def run(self, command: list[str]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        recording_path = self.output_dir / "recording.speedscope.json"
        log_path = self.output_dir / "py-spy.log"

        started_at = time.monotonic()
        spy = self._start_py_spy(command, recording_path, log_path)
        titles = ProcessTitles(spy.pid)
        with _ForwardedSignals(spy):
            exit_code = spy.wait()
        run_time = time.monotonic() - started_at
        titles_by_pid = titles.stop()

        if exit_code != 0 or not recording_path.exists():
            raise RuntimeError(f"py-spy failed (exit code {exit_code}):\n{log_path.read_text().strip()}")

        main_pid = self._command_pid(titles_by_pid, command)
        self._write_results(SpeedscopeRecording(recording_path), titles_by_pid, main_pid, run_time)
        recording_path.unlink()
        logger.info(f"\nProfiling results: {self.output_dir}/")
        logger.info("  Open the .speedscope.json files at https://www.speedscope.app/")

    def _start_py_spy(self, command: list[str], recording_path: Path, log_path: Path) -> subprocess.Popen:
        executable = shutil.which("py-spy")
        if executable is None:
            raise RuntimeError("py-spy not found on PATH. Install with `pip install py-spy`.")

        # Pausing every process for each sample made a small training take twice as long, against 1.4x without.
        spy_command = [
            executable, "record",
            "--subprocesses",
            "--nonblocking",
            "--rate", str(self._SAMPLE_RATE_HZ),
            "--format", "speedscope",
            "--output", str(recording_path),
            "--", *command,
        ]
        with open(log_path, "w") as log_file:
            return subprocess.Popen(spy_command, stderr=log_file, start_new_session=True)

    def _write_results(
        self,
        recording: SpeedscopeRecording,
        titles_by_pid: dict[int, list[str]],
        main_pid: Optional[int],
        run_time: float,
    ) -> None:
        pids_by_group: dict[str, list[int]] = defaultdict(list)
        for pid in recording.pids():
            group = _MAIN_GROUP if pid == main_pid else self._group_of(titles_by_pid.get(pid, []))
            pids_by_group[group].append(pid)

        summary_lines = [f"Total run time: {run_time:.2f}s ({run_time / 60:.2f}m)", ""]
        for group, pids in sorted(pids_by_group.items()):
            for i, pid in enumerate(pids):
                file_name = f"{group}.speedscope.json" if len(pids) == 1 else f"{group}_{i}.speedscope.json"
                title = self._last_title(titles_by_pid, pid)
                recording.write_process(self.output_dir / file_name, pid, title)
                summary_lines.append(self._summary_line(file_name, pid, recording, title))

            if len(pids) > 1:
                file_name = f"{group}_all.speedscope.json"
                recording.write_merged(self.output_dir / file_name, pids, f"{group} (aggregated)")

        (self.output_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n")

    @staticmethod
    def _command_pid(titles_by_pid: dict[int, list[str]], command: list[str]) -> Optional[int]:
        command_title = " ".join(command)
        for pid, titles in titles_by_pid.items():
            if command_title in titles:
                return pid
        return None

    @staticmethod
    def _group_of(titles: list[str]) -> str:
        ray_names = [
            title.removeprefix(_RAY_TITLE_PREFIX).split(".")[0]
            for title in titles
            if title.startswith(_RAY_TITLE_PREFIX)
        ]
        working_names = [name for name in ray_names if name != _IDLE_GROUP]
        if working_names:
            return working_names[-1]
        if ray_names:
            return _IDLE_GROUP
        if titles:
            return Profiler._program_of(titles[-1])
        return _UNKNOWN_GROUP

    @staticmethod
    def _program_of(title: str) -> str:
        arguments = title.split()
        scripts = [argument for argument in arguments if argument.endswith(".py")]
        program = scripts[0] if scripts else arguments[0]
        return Path(program).stem

    @staticmethod
    def _last_title(titles_by_pid: dict[int, list[str]], pid: int) -> str:
        titles = titles_by_pid.get(pid)
        return titles[-1] if titles else f"process {pid}"

    @staticmethod
    def _summary_line(file_name: str, pid: int, recording: SpeedscopeRecording, title: str) -> str:
        sampled_seconds = sum(thread.sampled_seconds for thread in recording.threads_of(pid))
        return f"{file_name:<45} pid {pid:<9} {sampled_seconds:>9.2f}s sampled   {title[:_SUMMARY_TITLE_LENGTH]}"


class _ForwardedSignals:
    """While active, passes SIGINT and SIGTERM on to the command py-spy runs, or to
    py-spy itself before the command has started."""

    _SIGNALS = (signal.SIGINT, signal.SIGTERM)

    def __init__(self, spy: subprocess.Popen) -> None:
        self._spy = psutil.Process(spy.pid)
        self._previous_handlers: dict[int, object] = {}

    def __enter__(self) -> _ForwardedSignals:
        for signum in self._SIGNALS:
            self._previous_handlers[signum] = signal.signal(signum, self._forward)
        return self

    def __exit__(self, *exc_info: object) -> None:
        for signum, handler in self._previous_handlers.items():
            signal.signal(signum, handler)

    def _forward(self, signum: int, frame: Optional[FrameType]) -> None:
        try:
            children = self._spy.children()
            target = children[0] if children else self._spy
            target.send_signal(signum)
        except psutil.NoSuchProcess:
            pass
