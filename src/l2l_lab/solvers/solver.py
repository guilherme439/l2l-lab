from abc import ABC, abstractmethod

from pettingzoo import AECEnv


class Solver(ABC):

    @abstractmethod
    def move_scores(self, env: AECEnv) -> dict[int, int]:
        """
            The game-theoretic score of each legal action, for the player about to move in `env`.
            A positive score wins, zero draws, a negative score loses, and a higher score is better.
        """
        ...
