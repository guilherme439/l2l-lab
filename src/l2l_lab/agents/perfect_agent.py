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

    @override
    def choose_action(self, env: AECEnv) -> int:
        scores = self._solver.move_scores(env)
        best_score = max(scores.values())
        best_actions = [action for action, score in scores.items() if score == best_score]
        return random.choice(best_actions)
