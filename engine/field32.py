"""Byte checks for the R32 examples. Geometry decisions still belong to repair27."""
from pathlib import Path
import sys,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

import repair27 as app
rv=app.rv
P2=('20250820143440','9b8f1fe7978dc7dda432b1e2a08eee74c1b5c976f61d69840ffbb9dfcc54fe9c',
    '844f9e5c91463b86492dc4626cdbb05b2f94c1be84899140b4649cb0ce632c6f',[7057,4196,4196],4704)
def check(ok,label):
    if not ok:raise ValueError(label)
