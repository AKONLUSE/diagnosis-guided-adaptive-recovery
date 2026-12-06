import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('DIMURE_ENCORE_ROOT',str(ROOT/'dependencies/encore'))
for path in ('main','main/system','main/runtime','dependencies/encore'):
    sys.path.insert(0,str(ROOT/path))
