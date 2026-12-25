import os
from pathlib import Path

MODELS_DIR = Path(os.environ.get("L2L_MODELS_DIR") or "models")
