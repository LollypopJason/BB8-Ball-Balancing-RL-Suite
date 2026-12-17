"""
project.py
==========

A project file (``*.bb8proj``) holds everything that describes one robot setup and how to train it: robot
geometry, randomisation, terrain, episode/reward, network, training and uncertainty settings, plus a name and
notes. Opening a project restores exactly that setup; nothing is taken from settings stored on this PC.

The file is JSON with a format tag and a schema version::

    {"format": "bb8proj", "project_version": 1, "name": "...", "notes": "...", "saved": "...",
     "app_version": "...", "config": {... AppConfig ...}}

``load_project`` also opens a plain AppConfig ``.json`` (older presets) and upgrades it.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple

from config_and_distributions import APP_VERSION, AppConfig, migrate_config_dict, timestamp

PROJECT_EXT = ".bb8proj"
PROJECT_VERSION = 1
# what a project owns: everything except where results go and how this PC renders / limits resources
NOT_IN_PROJECT = ("workspace_dir", "viewer", "resources")


def save_project(path: str, cfg: AppConfig, name: Optional[str] = None, notes: str = "") -> str:
    if not path.endswith(PROJECT_EXT):
        path += PROJECT_EXT
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    data = {"format": "bb8proj", "project_version": PROJECT_VERSION,
            "name": name or os.path.splitext(os.path.basename(path))[0], "notes": notes,
            "saved": timestamp(), "app_version": APP_VERSION, "config": cfg.to_dict()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)                     # never leave a half-written project behind
    return path


def load_project(path: str, base: Optional[AppConfig] = None) -> Tuple[AppConfig, dict]:
    """Returns (config, meta). ``base`` supplies the PC-specific parts (workspace, viewer, resources)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("format") == "bb8proj":
        meta = {k: v for k, v in data.items() if k != "config"}
        cfg_d = data.get("config", {})
    else:                                     # a plain configuration preset (.json)
        meta = {"name": os.path.splitext(os.path.basename(path))[0], "notes": "", "legacy": True}
        cfg_d = data
    cfg = AppConfig.from_dict(migrate_config_dict(cfg_d))
    if base is not None:
        for k in NOT_IN_PROJECT:
            setattr(cfg, k, getattr(base, k))
    return cfg, meta


def project_summary(path: str) -> dict:
    """Name, notes and a one-line robot description for lists (start window)."""
    try:
        cfg, meta = load_project(path)
    except (OSError, ValueError):
        return {}
    rc = cfg.robot
    return {"name": meta.get("name", ""), "notes": meta.get("notes", ""),
            "model": (f"Stepper bench, {cfg.bench_rl.task} task" if cfg.model_type == "stepper_bench" else
                      "Head on tilting board, " + ("drive uphill" if cfg.head_board.task == "climb" else
                                                   "stay at start") if cfg.model_type == "head_board" else
                      f"BB-8, ball Ø {rc.ball_radius_m * 200:.0f} cm, zenith {rc.zenith_angle_deg:g}°"),
            "model_type": cfg.model_type,
            "steps": cfg.training.total_timesteps,
            "uncertainty": cfg.uncertainty.percent}


__all__ = ["PROJECT_EXT", "save_project", "load_project", "project_summary"]
