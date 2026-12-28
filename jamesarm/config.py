import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        known_dict = isinstance(out.get(k), dict) and isinstance(v, dict)
        out[k] = _merge(out[k], v) if known_dict and k != "markers" else v
    return out


def load(path=None, overrides=None):
    # [cheesecake] config.yaml = defaults, an optional second file overrides it
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    cfg = _merge(cfg, overrides)
    cfg["data_dir"] = str((ROOT / cfg["data_dir"]).resolve())
    Path(cfg["data_dir"]).mkdir(parents=True, exist_ok=True)
    return cfg


def load_calib(cfg):
    p = Path(cfg["data_dir"]) / "calibration.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_calib(cfg, **parts):
    data = {**load_calib(cfg), **parts}
    p = Path(cfg["data_dir"]) / "calibration.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)
    return data
