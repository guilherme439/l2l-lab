from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from omegaconf import OmegaConf
from pydantic import ConfigDict, TypeAdapter, with_config

from l2l_lab.configs.common.env_config import EnvConfig
from l2l_lab.configs.testing.agents import AgentConfig


@dataclass
class WonOpeningsConfig:
    count: int
    min_moves: int = 1
    max_moves: int = 8


@dataclass
class MistakesConfig:
    positions: int
    random_move_chance: float = 0.25


@with_config(ConfigDict(extra="forbid"))
@dataclass
class PerfectPlayConfig:
    env: EnvConfig
    players: list[AgentConfig]
    first_move_games: int = 0
    won_openings: Optional[WonOpeningsConfig] = None
    mistakes: Optional[MistakesConfig] = None
    seed: int = 0

    @classmethod
    def from_yaml(cls, path: str | Path) -> PerfectPlayConfig:
        return cls.from_dict(OmegaConf.to_container(OmegaConf.load(path), resolve=True))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerfectPlayConfig:
        return TypeAdapter(cls).validate_python(data)
