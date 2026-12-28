import json
import sys
from pathlib import Path

import pytest

from _train_utils import checkpoint_iterations
from l2l_lab.configs.training.training_config import TrainingConfig
from l2l_lab.profiling import Profiler

CONFIG_DIR = Path(__file__).parent / "configs"


@pytest.mark.profiling
@pytest.mark.parametrize(
    ("config_name", "worker_groups"),
    [
        ("profiling_alphazero_connect_four.yml", ["Gamer", "Reanalyser"]),
        ("profiling_ppo_connect_four.yml", ["MultiAgentEnvRunner"]),
    ],
)
def test_profiling_connect_four(
    config_name: str, worker_groups: list[str], tmp_path: Path, monkeypatch, clean_test_model_dirs
) -> None:
    """Trains on connect four under the profiler, which records the main process and the backend's workers."""
    config_path = CONFIG_DIR / config_name
    config = TrainingConfig.from_yaml(config_path)
    final_iteration = config.backend.algorithm.total_iterations - 1
    profiled_files = ["main.speedscope.json", *(f"{group}_all.speedscope.json" for group in worker_groups)]

    monkeypatch.setenv("WANDB_MODE", "disabled")
    Profiler(tmp_path).run([sys.executable, "-m", "l2l_lab.cli", "train", "--config", str(config_path)])

    assert final_iteration in checkpoint_iterations(config.name), "training did not reach its last iteration"
    assert (tmp_path / "summary.txt").exists(), "no summary was written"
    for file_name in profiled_files:
        path = tmp_path / file_name
        assert path.exists(), f"{file_name} was not written: {sorted(p.name for p in tmp_path.iterdir())}"
        assert _sampled_seconds(path) > 0, f"{file_name} holds no samples"


def _sampled_seconds(path: Path) -> float:
    document = json.loads(path.read_text())
    return sum(sum(profile["weights"]) for profile in document["profiles"])
