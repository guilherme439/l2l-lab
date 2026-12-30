import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from pettingzoo import AECEnv

from l2l_lab.agents import Agent, PerfectAgent
from l2l_lab.configs.testing.perfect_play_config import (MistakesConfig,
                                                         PerfectPlayConfig,
                                                         WonOpeningsConfig)
from l2l_lab.envs.registry import create_env
from l2l_lab.solvers import create_solver
from l2l_lab.testing.tester import GameResults, Tester

logger = logging.getLogger("l2l_lab")


@dataclass
class Position:
    moves: list[int]
    player_to_move: str
    move_scores: dict[int, int]


@dataclass
class MistakeResults:
    mistakes: int
    positions: int

    @property
    def mistake_rate(self) -> float:
        return self.mistakes / self.positions if self.positions > 0 else 0.0


@dataclass
class PerfectPlayResults:
    player: str
    first_move_games: Optional[GameResults]
    won_openings: Optional[GameResults]
    mistakes: Optional[MistakeResults]


class PerfectPlayTester:
    """
        Measures how close each player comes to perfect play, in a game that has a solver.
        Every player plays the same openings and faces the same positions:

        - first move games: the player moves first, against the perfect player.
        - won openings: the player starts from openings of random moves that it should win, against the perfect player.
        - mistakes: how often the player's move throws away a win or a draw, in positions where some move does.
          The positions come from games of the perfect player that, at each move, plays at random instead
          with `random_move_chance`.
    """

    def __init__(self, config_path: str | Path) -> None:
        self.config = PerfectPlayConfig.from_yaml(config_path)
        self._solver = create_solver(self.config.env.name)

    def test(self) -> list[PerfectPlayResults]:
        rng = random.Random(self.config.seed)
        won_openings = self._won_openings(self.config.won_openings, rng) if self.config.won_openings else []
        mistake_positions = self._mistake_positions(self.config.mistakes, rng) if self.config.mistakes else []
        perfect = PerfectAgent(self._solver)

        all_results: list[PerfectPlayResults] = []
        for player_config in self.config.players:
            player = Tester.create_agent(player_config, self.config.env)
            results = PerfectPlayResults(
                player=player.name,
                first_move_games=self._first_move_games(player, perfect) if self.config.first_move_games else None,
                won_openings=self._games_from(won_openings, player, perfect) if won_openings else None,
                mistakes=self._mistakes(mistake_positions, player) if mistake_positions else None,
            )
            PerfectPlayTester._log(results)
            all_results.append(results)

        return all_results

    @staticmethod
    def _log(results: PerfectPlayResults) -> None:
        logger.info(f"\n{results.player}")
        if results.first_move_games:
            PerfectPlayTester._log_games("First move games", results.first_move_games)
        if results.won_openings:
            PerfectPlayTester._log_games("Won openings", results.won_openings)
        if results.mistakes:
            mistakes = results.mistakes
            logger.info(f"  Mistakes:          {mistakes.mistakes} in {mistakes.positions} positions ({mistakes.mistake_rate:.2%})")

    @staticmethod
    def _log_games(title: str, results: GameResults) -> None:
        logger.info(
            f"  {title + ':':<18} {results.wins} won, {results.draws} drawn, {results.losses} lost "
            f"of {results.total} ({results.win_rate:.1%} won, {results.avg_time_per_game:.1f}s/game)"
        )

    @staticmethod
    def _throws_away(action: int, move_scores: dict[int, int]) -> bool:
        best_outcome = max(np.sign(score) for score in move_scores.values())
        return np.sign(move_scores[action]) < best_outcome

    @staticmethod
    def _replay(env: AECEnv, moves: list[int]) -> None:
        env.reset()
        for action in moves:
            env.step(action)

    def _first_move_games(self, player: Agent, perfect: Agent) -> GameResults:
        return Tester.play_games(player, perfect, self.config.env, self.config.first_move_games)

    def _games_from(self, openings: list[Position], player: Agent, perfect: Agent) -> GameResults:
        """Games against the perfect player, one from each opening, where the player is the one to move."""
        start_time = time.time()
        wins, losses, draws = 0, 0, 0
        for opening in openings:
            if opening.player_to_move == "player_0":
                results = Tester.play_games(player, perfect, self.config.env, 1, opening=opening.moves)
                wins, losses = wins + results.wins, losses + results.losses
            else:
                results = Tester.play_games(perfect, player, self.config.env, 1, opening=opening.moves)
                wins, losses = wins + results.losses, losses + results.wins
            draws += results.draws

        return GameResults(wins, losses, draws, len(openings), elapsed_time=time.time() - start_time)

    def _mistakes(self, positions: list[Position], player: Agent) -> MistakeResults:
        env = create_env(self.config.env.name, **self.config.env.kwargs)
        mistakes = 0
        for position in positions:
            PerfectPlayTester._replay(env, position.moves)
            action = player.choose_action(env)
            if PerfectPlayTester._throws_away(action, position.move_scores):
                mistakes += 1

        return MistakeResults(mistakes, len(positions))

    def _won_openings(self, config: WonOpeningsConfig, rng: random.Random) -> list[Position]:
        """Openings of random moves after which the player to move wins. An opening can come up more than once."""
        env = create_env(self.config.env.name, **self.config.env.kwargs)
        openings: list[Position] = []
        while len(openings) < config.count:
            env.reset()
            moves: list[int] = []
            for _ in range(rng.randint(config.min_moves, config.max_moves)):
                legal_actions = np.flatnonzero(env.observe(env.agent_selection)["action_mask"])
                action = int(rng.choice(legal_actions))
                env.step(action)
                moves.append(action)
                if Tester.is_game_over(env):
                    break
            if Tester.is_game_over(env):
                continue

            move_scores = self._solver.move_scores(env)
            if max(move_scores.values()) > 0:
                openings.append(Position(moves, env.agent_selection, move_scores))

        logger.info(f"{len(openings)} won openings, of {config.min_moves} to {config.max_moves} moves")
        return openings

    def _mistake_positions(self, config: MistakesConfig, rng: random.Random) -> list[Position]:
        env = create_env(self.config.env.name, **self.config.env.kwargs)
        positions: list[Position] = []
        while len(positions) < config.positions:
            env.reset()
            moves: list[int] = []
            while not Tester.is_game_over(env) and len(positions) < config.positions:
                move_scores = self._solver.move_scores(env)
                if any(PerfectPlayTester._throws_away(action, move_scores) for action in move_scores):
                    positions.append(Position(list(moves), env.agent_selection, move_scores))

                if rng.random() < config.random_move_chance:
                    action = rng.choice(list(move_scores))
                else:
                    action = rng.choice(PerfectAgent.best_actions(move_scores))
                env.step(action)
                moves.append(action)

        logger.info(f"{len(positions)} positions where a move throws away a win or a draw")
        return positions
