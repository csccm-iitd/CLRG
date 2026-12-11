"""Figures read their numbers only from results/*.json (written by tools/record.py), never from values typed in a script.

    from results import R
    R("retention", "CIFAR d=64/CLRG (ours).ret")      # -> float; KeyError names the missing number
"""
import json
from functools import lru_cache
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


@lru_cache(maxsize=None)
def _group(name):
    f = RES / f"{name}.json"
    if not f.exists():
        raise FileNotFoundError(f"results/{name}.json is missing: run the script that records group '{name}' first")
    return json.loads(f.read_text())


def R(group, key):
    d = _group(group)
    if key not in d:
        raise KeyError(f"results/{group}.json has no '{key}'")
    return d[key]
