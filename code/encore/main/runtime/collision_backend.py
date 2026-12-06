import os
from pathlib import Path
import sys


def activate():
    configured = os.environ.get('DIMURE_ENCORE_ROOT')
    root = Path(configured) if configured else Path(__file__).resolve().parents[2] / 'dependencies/encore'
    if not (root / 'heron/config.py').is_file():
        raise RuntimeError('DIMURE_ENCORE_ROOT must point to the bundled DiMuRe backend')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def model_python(default=None):
    return os.environ.get('DIMURE_MODEL_PYTHON', sys.executable)
