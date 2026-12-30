import os
import subprocess
from pathlib import Path
from typing import Optional, override

from pettingzoo import AECEnv

from l2l_lab.solvers.solver import Solver

_COLUMNS = 7
_ROWS = 6
_ILLEGAL_SCORE = -1000


class ConnectFourSolver(Solver):
    """
        Pascal Pons' connect four solver (https://github.com/PascalPons/connect4), running in a process of its own.
        The `L2L_CONNECT_FOUR_SOLVER` environment variable names the folder it was built in,
        which holds the `c4solver` program and its opening book, `7x6.book`.
        A win's score is higher the sooner it comes, and a loss's the later.
    """

    def __init__(self) -> None:
        solver_dir = os.environ.get("L2L_CONNECT_FOUR_SOLVER")
        if solver_dir is None:
            raise ValueError("L2L_CONNECT_FOUR_SOLVER must name the folder where the connect four solver was built")

        program = Path(solver_dir) / "c4solver"
        opening_book = Path(solver_dir) / "7x6.book"
        self._process = subprocess.Popen(
            [program, "-a", "-b", opening_book],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    @override
    def move_scores(self, env: AECEnv) -> dict[int, int]:
        moves = ConnectFourSolver._moves_reaching(env.unwrapped.board)
        self._process.stdin.write(moves + "\n")
        self._process.stdin.flush()

        reply = self._process.stdout.readline().split()
        scores = [int(score) for score in reply[-_COLUMNS:]]
        return {column: score for column, score in enumerate(scores) if score != _ILLEGAL_SCORE}

    @staticmethod
    def _moves_reaching(board: list[int]) -> str:
        """A sequence of moves that reaches `board`, in the solver's notation: columns numbered from 1."""
        stacks = [ConnectFourSolver._column_from_bottom(board, column) for column in range(_COLUMNS)]
        moves = ConnectFourSolver._replay(stacks, (0,) * _COLUMNS, set())
        return "".join(str(column + 1) for column in moves)

    @staticmethod
    def _column_from_bottom(board: list[int], column: int) -> list[int]:
        cells = [board[row * _COLUMNS + column] for row in reversed(range(_ROWS))]
        return [piece for piece in cells if piece != 0]

    @staticmethod
    def _replay(
        stacks: list[list[int]],
        heights: tuple[int, ...],
        dead_ends: set[tuple[int, ...]],
    ) -> Optional[list[int]]:
        """Searches for an order in which the players, taking turns, stack the pieces of every column."""
        played = sum(heights)
        if played == sum(len(stack) for stack in stacks):
            return []
        if heights in dead_ends:
            return None

        piece = 1 + played % 2
        for column, stack in enumerate(stacks):
            height = heights[column]
            if height == len(stack) or stack[height] != piece:
                continue

            next_heights = heights[:column] + (height + 1,) + heights[column + 1:]
            rest = ConnectFourSolver._replay(stacks, next_heights, dead_ends)
            if rest is not None:
                return [column] + rest

        dead_ends.add(heights)
        return None
