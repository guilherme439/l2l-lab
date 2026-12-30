from dataclasses import dataclass
from typing import Literal

from .agent_config import BaseAgentConfig


@dataclass
class PerfectAgentConfig(BaseAgentConfig):
    agent_type: Literal["perfect"] = "perfect"
