import json
from pathlib import Path

from l2l_lab.profiling.speedscope import SpeedscopeRecording

_PROCESS_FRAMES = [
    {"name": 'process 1:"python -m l2l_lab.cli train"', "file": "", "line": 0, "col": None},
    {"name": 'process 7:"raylet"', "file": "", "line": 0, "col": None},
]
_PLAY = {"name": "play", "file": "gamer.py", "line": 10, "col": None}
_SEARCH = {"name": "search", "file": "mcts.py", "line": 20, "col": None}
_TRAIN = {"name": "train", "file": "trainer.py", "line": 30, "col": None}


def test_a_process_keeps_its_threads_without_the_parent_process_frames(tmp_path: Path) -> None:
    recording_path = _write_recording(tmp_path, [
        _thread(1, 1, "MainThread", [[_TRAIN]]),
        _thread(2, 2, "MainThread", [[_PLAY], [_PLAY, _SEARCH]]),
        _thread(2, 3, "", [[_SEARCH]]),
    ])
    expected_profiles = [
        ('Thread 2 "MainThread"', [["play"], ["play", "search"]]),
        ('Thread 3 ""', [["search"]]),
    ]

    SpeedscopeRecording(recording_path).write_process(tmp_path / "gamer.json", 2, "ray::Gamer")

    assert _profiles_in(tmp_path / "gamer.json") == expected_profiles


def test_merging_joins_the_threads_that_share_a_name(tmp_path: Path) -> None:
    recording_path = _write_recording(tmp_path, [
        _thread(2, 2, "MainThread", [[_PLAY]]),
        _thread(2, 3, "", [[_SEARCH]]),
        _thread(4, 4, "MainThread", [[_PLAY, _SEARCH]]),
    ])
    expected_profiles = [
        ("(unnamed) (aggregated ×1)", [["search"]]),
        ("MainThread (aggregated ×2)", [["play"], ["play", "search"]]),
    ]

    SpeedscopeRecording(recording_path).write_merged(tmp_path / "gamers.json", [2, 4], "Gamer (aggregated)")

    assert _profiles_in(tmp_path / "gamers.json") == expected_profiles


def test_a_frame_that_is_not_utf8_is_read(tmp_path: Path) -> None:
    garbled_frame = {"name": "", "file": "GARBLED", "line": 0, "col": None}
    recording_path = _write_recording(tmp_path, [_thread(2, 2, "MainThread", [[_PLAY, garbled_frame]])])
    recording_path.write_bytes(recording_path.read_bytes().replace(b"GARBLED", b"\xff\x8f"))
    expected_stack_files = [["gamer.py", "��"]]

    SpeedscopeRecording(recording_path).write_process(tmp_path / "gamer.json", 2, "ray::Gamer")

    assert _stack_files_in(tmp_path / "gamer.json") == expected_stack_files


def _thread(pid: int, tid: int, name: str, stacks: list[list[dict]]) -> tuple[str, list[list[dict]]]:
    parent_frames = _PROCESS_FRAMES if pid != 1 else _PROCESS_FRAMES[:1]
    return f'Process {pid} Thread {tid} "{name}"', [[*parent_frames, *stack] for stack in stacks]


def _write_recording(folder: Path, threads: list[tuple[str, list[list[dict]]]]) -> Path:
    frames: list[dict] = []
    profiles = []
    for name, stacks in threads:
        samples = [[_index_of(frame, frames) for frame in stack] for stack in stacks]
        profiles.append({
            "type": "sampled",
            "name": name,
            "unit": "seconds",
            "startValue": 0.0,
            "endValue": 0.01 * len(samples),
            "samples": samples,
            "weights": [0.01] * len(samples),
        })

    path = folder / "recording.speedscope.json"
    path.write_text(json.dumps({"shared": {"frames": frames}, "profiles": profiles}))
    return path


def _index_of(frame: dict, frames: list[dict]) -> int:
    if frame not in frames:
        frames.append(frame)
    return frames.index(frame)


def _profiles_in(path: Path) -> list[tuple[str, list[list[str]]]]:
    document = json.loads(path.read_text())
    frames = document["shared"]["frames"]
    return [
        (profile["name"], [[frames[index]["name"] for index in stack] for stack in profile["samples"]])
        for profile in document["profiles"]
    ]


def _stack_files_in(path: Path) -> list[list[str]]:
    document = json.loads(path.read_text())
    frames = document["shared"]["frames"]
    return [[frames[index]["file"] for index in stack] for stack in document["profiles"][0]["samples"]]
