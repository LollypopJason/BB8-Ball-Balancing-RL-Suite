"""
sensitivity.py
==============

Sensitivity report: change ONE physical value at a time by -x % and +x % (everything else exact, no other
randomisation) and measure how a controller copes: survival, falls, drift. The result shows which values you
must measure precisely on the real robot and which hardly matter.

``run_sensitivity(policy, cfg, percent=10)`` returns a list of rows (pure Python, usable without the GUI);
``SensitivityDialog`` in the app runs it in the background and draws a tornado chart.
"""
from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from config_and_distributions import AppConfig, _scale_dp

# (label, how to change it). "rel": attribute on cfg.robot scaled by (1 +- p); "abs": attribute shifted by
# +- p/100 * span; "dp": a randomisation distribution moved as a whole (its nominal value).
PARAMS: List[Tuple[str, str, str, float]] = [
    ("Ball radius", "rel", "robot.ball_radius_m", 0.0),
    ("Ball mass", "dp", "randomization.ball.mass_kg", 0.0),
    ("Ball inertia factor", "rel", "robot.ball_inertia_factor", 0.0),
    ("Head mass", "dp", "randomization.head.mass_kg", 0.0),          # the env draws the head mass from here
    ("Head CoG height", "rel", "robot.head_cog_height_m", 0.0),
    ("Head CoM offset (front)", "abs", "robot.head_cog_offset_x_m", 0.15),
    ("Zenith angle", "rel", "robot.zenith_angle_deg", 0.0),
    ("Wheel diameter", "rel", "robot.wheel_diameter_m", 0.0),
    ("Motor torque", "rel", "robot.stepper_holding_torque_nm", 0.0),
    ("IMU height", "rel", "robot.imu_height_m", 0.0),
]


@dataclass
class SensitivityRow:
    label: str
    minus: Dict[str, float] = field(default_factory=dict)
    plus: Dict[str, float] = field(default_factory=dict)

    def impact(self, baseline: Dict[str, float]) -> float:
        """How much the worse side hurts (seconds of survival lost + falls + drift), for sorting."""
        def cost(ev):
            return ((baseline["survival_s"] - ev["survival_s"]) + 5.0 * ev["falls"]
                    + 2.0 * max(0.0, ev["drift_m"] - baseline["drift_m"])
                    + 0.5 * max(0.0, ev["max_tilt_deg"] - baseline["max_tilt_deg"]))
        return max(cost(self.minus), cost(self.plus))


def _get(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def _set(obj, path, value):
    parts = path.split(".")
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)


def changed_config(cfg: AppConfig, kind: str, path: str, span: float, sign: float, percent: float) -> AppConfig:
    c = copy.deepcopy(cfg)
    f = sign * percent / 100.0
    if kind == "rel":
        _set(c, path, _get(c, path) * (1.0 + f))
    elif kind == "abs":
        _set(c, path, _get(c, path) + f * span)
    elif kind == "dp":
        _set(c, path, _scale_dp(_get(c, path), 1.0 + f))
    return c


def _evaluate(policy, cfg: AppConfig, episodes: int, seconds: float) -> Dict[str, float]:
    from rl_onnx_cpp_engine import evaluate_policy
    if hasattr(policy, "reset"):
        policy.reset()
    ev = evaluate_policy(policy, cfg, episodes=episodes, seed=4242, difficulty=0.0, max_seconds=seconds)
    return {"survival_s": float(ev["mean_survival_s"]), "falls": int(ev["falls"]),
            "drift_m": float(ev["mean_drift_m"]), "max_tilt_deg": float(ev.get("mean_max_tilt_deg", 0.0)),
            "episode_s": float(ev["max_episode_s"])}


def run_sensitivity(policy_factory: Callable[[AppConfig], object], cfg: AppConfig, percent: float = 10.0,
                    episodes: int = 3, seconds: float = 10.0, params=None,
                    progress: Optional[Callable[[int, int, str], bool]] = None):
    """Returns (baseline, rows sorted by impact, worst first). The controller is built ONCE for the values you
    entered (``policy_factory(cfg)``) and then runs on robots where one value differs - exactly the situation of
    a measurement error. ``progress(done, total, label)`` may return False to cancel."""
    base_cfg = copy.deepcopy(cfg)
    base_cfg.uncertainty.percent = 0.0                 # isolate one value at a time
    base_cfg.disturbance.enabled = False
    params = params or PARAMS
    total = 1 + 2 * len(params)
    if progress and progress(0, total, "exact robot") is False:
        return None, []
    policy = policy_factory(base_cfg)
    baseline = _evaluate(policy, base_cfg, episodes, seconds)
    rows, done = [], 1
    for label, kind, path, span in params:
        row = SensitivityRow(label)
        for sign in (-1.0, 1.0):
            if progress and progress(done, total, f"{label} {'-' if sign < 0 else '+'}{percent:g} %") is False:
                return baseline, rows
            c = changed_config(base_cfg, kind, path, span, sign, percent)
            ev = _evaluate(policy, c, episodes, seconds)
            if sign < 0:
                row.minus = ev
            else:
                row.plus = ev
            done += 1
        rows.append(row)
    rows.sort(key=lambda r: r.impact(baseline), reverse=True)
    if progress:
        progress(total, total, "done")
    return baseline, rows


def save_csv(path: str, baseline: Dict[str, float], rows: List[SensitivityRow], percent: float) -> str:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["value", f"-{percent:g}% survival_s", f"-{percent:g}% falls", f"-{percent:g}% drift_m",
                    f"+{percent:g}% survival_s", f"+{percent:g}% falls", f"+{percent:g}% drift_m"])
        w.writerow(["(exact robot)", baseline["survival_s"], baseline["falls"], baseline["drift_m"], "", "", ""])
        for r in rows:
            w.writerow([r.label, r.minus["survival_s"], r.minus["falls"], r.minus["drift_m"],
                        r.plus["survival_s"], r.plus["falls"], r.plus["drift_m"]])
    return path


__all__ = ["PARAMS", "SensitivityRow", "run_sensitivity", "changed_config", "save_csv"]
