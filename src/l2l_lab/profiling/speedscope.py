import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_PROFILE_NAME_RE = re.compile(r'^Process (\d+) Thread (\d+) "(.*)"$')
_PROCESS_FRAME_RE = re.compile(r'^process \d+:".*"$', re.DOTALL)
_SCHEMA_URL = "https://www.speedscope.app/file-format-schema.json"


@dataclass
class ThreadProfile:
    pid: int
    tid: int
    name: str
    samples: list[list[int]]
    weights: list[float]

    @property
    def sampled_seconds(self) -> float:
        return sum(self.weights)


@dataclass
class _Profile:
    name: str
    samples: list[list[int]]
    weights: list[float]


class SpeedscopeRecording:
    """A speedscope file that py-spy recorded with `--subprocesses`, read back one thread
    at a time, and written out again for any subset of its processes.

    Every sample is a stack of indices into the recording's frames, outermost first.
    The frames py-spy adds for the chain of parent processes are left out, since each
    file written holds the processes it is about.
    """

    def __init__(self, path: Path) -> None:
        # A frame that py-spy read while the process changed it can hold bytes that are not UTF-8.
        with open(path, encoding="utf-8", errors="replace") as file:
            document = json.load(file)
        self._frames: list[dict] = document["shared"]["frames"]
        process_frames = {
            index for index, frame in enumerate(self._frames)
            if _PROCESS_FRAME_RE.match(frame["name"])
        }
        self.threads = [self._read_thread(profile, process_frames) for profile in document["profiles"]]

    def pids(self) -> list[int]:
        return sorted({thread.pid for thread in self.threads})

    def threads_of(self, pid: int) -> list[ThreadProfile]:
        return [thread for thread in self.threads if thread.pid == pid]

    def write_process(self, path: Path, pid: int, title: str) -> None:
        """Write the threads of process `pid`, one profile each."""
        profiles = [
            _Profile(f'Thread {thread.tid} "{thread.name}"', thread.samples, thread.weights)
            for thread in self.threads_of(pid)
        ]
        self._write(path, title, profiles)

    def write_merged(self, path: Path, pids: list[int], title: str) -> None:
        """Write the threads of every process in `pids`, merging the threads that share a name
        into a single profile that holds the samples of all of them."""
        threads_by_name: dict[str, list[ThreadProfile]] = defaultdict(list)
        for pid in pids:
            for thread in self.threads_of(pid):
                threads_by_name[thread.name].append(thread)

        profiles = []
        for name, threads in sorted(threads_by_name.items()):
            display_name = f"{name or '(unnamed)'} (aggregated ×{len(threads)})"
            samples = [stack for thread in threads for stack in thread.samples]
            weights = [weight for thread in threads for weight in thread.weights]
            profiles.append(_Profile(display_name, samples, weights))
        self._write(path, title, profiles)

    def _read_thread(self, profile: dict, process_frames: set[int]) -> ThreadProfile:
        match = _PROFILE_NAME_RE.match(profile["name"])
        if match is None:
            raise ValueError(f"Not a profile py-spy recorded with --subprocesses: {profile['name']!r}")

        pid, tid, name = match.groups()
        samples = [
            [index for index in stack if index not in process_frames]
            for stack in profile["samples"]
        ]
        return ThreadProfile(int(pid), int(tid), name, samples, profile["weights"])

    def _write(self, path: Path, title: str, profiles: list[_Profile]) -> None:
        frames: list[dict] = []
        new_index: dict[int, int] = {}
        written_profiles = []
        for profile in profiles:
            samples = [
                [self._remap(index, frames, new_index) for index in stack]
                for stack in profile.samples
            ]
            written_profiles.append({
                "type": "sampled",
                "name": profile.name,
                "unit": "seconds",
                "startValue": 0.0,
                "endValue": sum(profile.weights),
                "samples": samples,
                "weights": profile.weights,
            })

        document = {
            "$schema": _SCHEMA_URL,
            "shared": {"frames": frames},
            "profiles": written_profiles,
            "exporter": "l2l-lab profiler",
            "name": title,
            "activeProfileIndex": 0,
        }
        with open(path, "w") as file:
            json.dump(document, file)

    def _remap(self, index: int, frames: list[dict], new_index: dict[int, int]) -> int:
        if index not in new_index:
            new_index[index] = len(frames)
            frames.append(self._frames[index])
        return new_index[index]
