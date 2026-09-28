"""Preset files: JSON with real-unit parameters, normalised parameters and optional uncertainty."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import torch

from .params import PARAM_NAMES, params_to_dict, dict_to_params

PRESET_DIR = Path(__file__).resolve().parents[1] / "presets"


def preset_dict(params: torch.Tensor, name: str = "preset", target: str = "", loss: str = "", loss_value=None,
                uncertainty: dict | None = None, method: str = "") -> dict:
    return {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "target": target,
        "method": method,
        "loss": loss,
        "loss_value": loss_value,
        "params": params_to_dict(params, real=True),
        "params_normalized": params_to_dict(params, real=False),
        "uncertainty_normalized": uncertainty or {},
    }


def save_preset(d: dict, path: Path | None = None) -> Path:
    path = Path(path) if path else PRESET_DIR / f"{d['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=2))
    return path


def load_preset(path) -> tuple[torch.Tensor, dict]:
    d = json.loads(Path(path).read_text())
    if "params_normalized" in d:
        p = dict_to_params(d["params_normalized"], real=False)
    else:
        p = dict_to_params(d["params"], real=True)
    return p, d
