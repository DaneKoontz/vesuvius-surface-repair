"""Preview one registered gap with R26B and an independently checked R25 backup."""
from pathlib import Path
import sys, json, argparse, tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

import repair24 as rv
import guard26b, method26, profile22

PRIMARY, BACKUP = 'R26B', 'R25'

def select_method(r25_reason, r26b_reason):
    if r25_reason:
        return None
    return BACKUP if r26b_reason else PRIMARY

def forecasts(b):
    """Use exactly the frozen Round 27 candidates. Never use a withheld target."""
    if rv.digest(ROOT/'coefficients/locked.json') != '1667e0ce8092be4d101e5442da3704098f6e3c95d2b36446ea58b64ef0a16aca':
        raise ValueError('Changed model')
    z, _ = rv.sheet22.build22(b)
    base, raw, info, _ = method26.proposals(b,method26.model())
    primary, _, guard, _ = guard26b.apply(b,z['sheet'],base,raw)
    shared = 'review threshold' if info['hold'] else info['previous_guard']
    reason = info['fallback'] or guard['rejection']
    return {PRIMARY:primary,BACKUP:base}, dict(shared=shared,rejected=reason,
        retained=guard['reverted'],partial=guard['partial'],full=guard['full'],priority=info['priority'])
