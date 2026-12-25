import os
import subprocess
import sys

import pytest

_PRINT_MODELS_DIR = "from l2l_lab._utils.paths import MODELS_DIR; print(MODELS_DIR)"


@pytest.mark.parametrize("env, expected", [
    ({}, "models"),
    ({"L2L_MODELS_DIR": ""}, "models"),
    ({"L2L_MODELS_DIR": "/somewhere/else"}, "/somewhere/else"),
])
def test_models_dir(env, expected):
    printed = subprocess.run(
        [sys.executable, "-c", _PRINT_MODELS_DIR], env=os.environ | env, capture_output=True, text=True, check=True,
    ).stdout
    assert printed.strip() == expected
