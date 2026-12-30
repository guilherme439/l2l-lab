import random
from typing import override

from pettingzoo import AECEnv

from l2l_lab.agents.agent import Agent
from l2l_lab.solvers import Solver


class PerfectAgent(Agent):
    """Plays the move the game's solver scores best, picking at random among the moves that tie for it."""

    def __init__(self, solver: Solver, name: str = "perfect") -> None:
        self._solver = solver
        self.name = name

    @staticmethod
    def best_actions(move_scores: dict[int, int]) -> list[int]:
        best_score = max(move_scores.values())
        return [action for action, score in move_scores.items() if score == best_score]

    @override
    def choose_action(self, env: AECEnv) -> int:
        move_scores = self._solver.move_scores(env)
        return random.choice(PerfectAgent.best_actions(move_scores))
