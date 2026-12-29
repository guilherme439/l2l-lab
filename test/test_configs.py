from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from l2l_lab.configs.testing.testing_config import TestingConfig
from l2l_lab.configs.training.training_config import TrainingConfig

CONFIG_DIR = Path(__file__).parent / "configs"


@pytest.mark.parametrize("section, unknown_key", [
    ([], "nme"),
    (["common"], "checkpoint_intervall"),
    (["network"], "num_filter"),
    (["backend", "algorithm", "config"], "lrr"),
])
def test_a_training_config_rejects_an_unknown_key(section: list[str], unknown_key: str) -> None:
    data = _config_data("ppo_convnet_tictactoe.yml")
    _section_of(data, section)[unknown_key] = 1

    with pytest.raises(ValidationError, match=unknown_key):
        TrainingConfig.from_dict(data)


def test_a_testing_config_rejects_an_unknown_key() -> None:
    data = _config_data("testing_test.yml")
    data["p1"]["unknown_option"] = 1

    with pytest.raises(ValidationError, match="unknown_option"):
        TestingConfig.from_dict(data)


def _config_data(file_name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / file_name) as file:
        return yaml.safe_load(file)


def _section_of(data: dict[str, Any], section: list[str]) -> dict[str, Any]:
    for key in section:
        data = data[key]
    return data
