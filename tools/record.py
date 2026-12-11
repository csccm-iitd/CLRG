"""Every reported number goes through record(): results/<group>.json holds {key: value}. verify.py and make_tex.py read only these files."""
from __future__ import annotations
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def record(group: str, key: str, **values) -> None:
    RES.mkdir(exist_ok=True)
    f = RES / f"{group}.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    for name, v in values.items():
        d[f"{key}.{name}"] = round(float(v), 6)
    f.write_text(json.dumps(d, indent=0, sort_keys=True) + "\n")
