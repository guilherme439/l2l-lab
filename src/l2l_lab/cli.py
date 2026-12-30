import argparse
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

from l2l_lab.profiling import Profiler
from l2l_lab.testing.perfect_play import PerfectPlayTester
from l2l_lab.testing.tester import Tester
from l2l_lab.training.trainer import Trainer
import logging

logger = logging.getLogger("l2l_lab")

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings(
    "ignore",
    message="Mean of empty slice",
    category=RuntimeWarning,
    module=r"ray\.rllib\.utils\.metrics\.stats\.ema",
)


DEFAULT_TRAINING_CONFIG_PATH = "configs/training/ppo_training_config.example.yml"
DEFAULT_TESTING_CONFIG_PATH = "configs/testing/testing_config.example.yml"
DEFAULT_PERFECT_PLAY_CONFIG_PATH = "configs/testing/perfect_play_config.example.yml"
PROFILING_DIR = Path("profiling")


def main():
    parser = argparse.ArgumentParser(description="L2L Lab - Training and Testing")
    parser.add_argument(
        "mode",
        choices=["train", "test", "perfect-play"],
        help="Run mode: 'train' for training, 'test' for checkpoint testing, 'perfect-play' for testing against a game's solver"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (defaults to standard paths based on mode)"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile the run with py-spy, its workers included, into profiling/<date and time>/"
    )

    args = parser.parse_args()

    try:
        if args.mode == "train":
            config_path = args.config or DEFAULT_TRAINING_CONFIG_PATH
            if args.profile:
                profile(args.mode, config_path)
            else:
                train(config_path)
        elif args.mode == "test":
            config_path = args.config or DEFAULT_TESTING_CONFIG_PATH
            if args.profile:
                profile(args.mode, config_path)
            else:
                test(config_path)
        elif args.mode == "perfect-play":
            config_path = args.config or DEFAULT_PERFECT_PLAY_CONFIG_PATH
            if args.profile:
                profile(args.mode, config_path)
            else:
                perfect_play(config_path)
        logger.info("\nDone!")
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        logger.error(f"\n✗ Error: {e}")
        traceback.print_exc()
        sys.exit(1)


def train(config_path: str):
    trainer = Trainer(config_path)
    trainer.train()


def test(config_path: str):
    try:
        tester = Tester(config_path)
        tester.test()

    except Exception as e:
        logger.error(f"\n✗ Error: {e}")
        traceback.print_exc()


def perfect_play(config_path: str) -> None:
    PerfectPlayTester(config_path).test()


def profile(mode: str, config_path: str) -> None:
    output_dir = PROFILING_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    Profiler(output_dir).run([sys.executable, "-m", "l2l_lab.cli", mode, "--config", config_path])


if __name__ == "__main__":
    main()
