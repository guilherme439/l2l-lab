import os

import pytest

from l2l_lab.agents import PerfectAgent
from l2l_lab.configs.common.env_config import EnvConfig
from l2l_lab.envs.registry import create_env
from l2l_lab.solvers import create_solver
from l2l_lab.testing.perfect_play import PerfectPlayTester
from l2l_lab.testing.tester import Tester

pytestmark = pytest.mark.skipif(
    "L2L_CONNECT_FOUR_SOLVER" not in os.environ,
    reason="needs the connect four solver, in L2L_CONNECT_FOUR_SOLVER",
)

CONNECT_FOUR = EnvConfig(name="connect_four", obs_space_format="channels_first", kwargs={})
PERFECT_PLAY_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "perfect_play_test.yml")


def test_connect_four_solver_scores_the_empty_board() -> None:
    expected_scores = {0: -2, 1: -1, 2: 0, 3: 1, 4: 0, 5: -1, 6: -2}

    env = create_env("connect_four")
    env.reset()

    assert create_solver("connect_four").move_scores(env) == expected_scores


def test_connect_four_solver_scores_a_position_reached_in_any_order() -> None:
    expected_scores = {0: 0, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 0}

    env = create_env("connect_four")
    env.reset()
    for action in [6, 5, 4, 3, 2, 1, 0]:
        env.step(action)

    assert create_solver("connect_four").move_scores(env) == expected_scores


def test_perfect_agent_moving_first_wins_against_itself() -> None:
    games = 4
    first = PerfectAgent(create_solver("connect_four"))
    second = PerfectAgent(create_solver("connect_four"))

    results = Tester.play_games(first, second, CONNECT_FOUR, games)

    assert results.wins == games


def test_perfect_play_tells_the_perfect_player_from_a_random_one() -> None:
    tester = PerfectPlayTester(PERFECT_PLAY_CONFIG_PATH)

    perfect, random = tester.test()

    assert perfect.first_move_games.wins == tester.config.first_move_games
    assert perfect.won_openings.wins == tester.config.won_openings.count
    assert perfect.mistakes.mistakes == 0
    assert random.mistakes.mistakes > 0
