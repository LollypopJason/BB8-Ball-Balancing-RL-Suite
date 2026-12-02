"""
setup_wizard.py
===============

Thorough, step-by-step Setup & Training Wizard for the BB-8 RL Suite & Deployment Studio.

Designed for long, deliberate robot configuration and training workflows:
* Step-by-step guided configuration of robot geometry, nominal head unit CoM offset
  (with an interactive 2D top-down CoM pad and live equilibrium-tilt readout),
  actuators/IMU, training mission & robustness criteria (randomized ground flatness,
  randomized head CoM offset relative to the vertical axis of the ball, ball
  imperfections, external pushes, actuator/sensor realism), reward shaping, live
  training execution, multi-condition robustness evaluation, and deployment export.
* Full wizard session save / load / auto-save (``.bb8wizard.json`` under
  ``<workspace>/wizard_sessions/``) so users can pause and resume at any time.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from config_and_distributions import (
    DP,
    _scale_dp,
    AppConfig,
    apply_robustness_preset,
    default_config,
    ensure_workspace,
    timestamp,
)


WIZARD_SCHEMA_VERSION = 1

WIZARD_STEPS: List[Tuple[str, str]] = [
    ("welcome", "1. Welcome & Session"),
    ("geometry", "2. Robot & Ball Geometry"),
    ("head_com", "3. Head Unit & CoM Offset"),
    ("actuators", "4. Motors, IMU & Control"),
    ("robustness", "5. Mission & Robustness Criteria"),
    ("rewards", "6. Episode & Reward Shaping"),
    ("training", "7. Training Plan & Execution"),
    ("export", "8. Evaluate & Export"),
]


# ============================================================================
# Robustness criteria presets & config mapping (pure Python, unit-testable)
# ============================================================================
def default_criteria(tier: str = "real_world") -> Dict[str, Any]:
    """Human-friendly robustness criteria dictionary for a named tier."""
    t = tier.lower().strip()
    if t == "ideal":
        return {
            "ground_flatness_on": False, "ground_tilt_max_deg": 0.0,
            "rough_ground_on": False, "rough_amp_mm": 0.0, "variable_grip_on": False,
            "ramps_on": False, "bumps_on": False,
            "head_com_rand_on": False, "head_com_xy_std_mm": 0.0, "head_com_z_std_mm": 0.0,
            "head_mass_spread_pct": 0.0,
            "ball_imperfections_on": False, "ball_non_sphericity_pct": 0.0,
            "ball_dent_mm": 0.0, "ball_com_offset_mm": 0.0, "ball_mass_spread_pct": 0.0,
            "pushes_on": False, "push_max_n": 0.0, "push_interval_s": 5.0,
            "actuator_sensor_on": False, "voltage_sag_min": 1.0,
            "latency_max_steps": 0, "imu_noise_scale": 0.0, "wheel_wear_pct": 0.0,
            "imu_mount_deg": 0.0, "sensor_dropout_pct": 0.0, "loop_jitter_pct": 0.0,
        }
    if t == "mild":
        return {
            "ground_flatness_on": True, "ground_tilt_max_deg": 2.0,
            "rough_ground_on": False, "rough_amp_mm": 4.0, "variable_grip_on": False,
            "ramps_on": False, "bumps_on": False,
            "head_com_rand_on": True, "head_com_xy_std_mm": 4.0, "head_com_z_std_mm": 5.0,
            "head_mass_spread_pct": 8.0,
            "ball_imperfections_on": True, "ball_non_sphericity_pct": 0.0,
            "ball_dent_mm": 0.0, "ball_com_offset_mm": 3.0, "ball_mass_spread_pct": 12.0,
            "pushes_on": False, "push_max_n": 3.0, "push_interval_s": 5.0,
            "actuator_sensor_on": True, "voltage_sag_min": 0.90,
            "latency_max_steps": 1, "imu_noise_scale": 0.8, "wheel_wear_pct": 1.0,
            "imu_mount_deg": 0.5, "sensor_dropout_pct": 0.0, "loop_jitter_pct": 0.0,
        }
    if t == "aggressive":
        return {
            "ground_flatness_on": True, "ground_tilt_max_deg": 7.0,
            "rough_ground_on": True, "rough_amp_mm": 14.0, "variable_grip_on": True,
            "ramps_on": False, "bumps_on": True,
            "head_com_rand_on": True, "head_com_xy_std_mm": 18.0, "head_com_z_std_mm": 15.0,
            "head_mass_spread_pct": 22.0,
            "ball_imperfections_on": True, "ball_non_sphericity_pct": 1.5,
            "ball_dent_mm": 4.0, "ball_com_offset_mm": 15.0, "ball_mass_spread_pct": 30.0,
            "pushes_on": True, "push_max_n": 10.0, "push_interval_s": 3.0,
            "actuator_sensor_on": True, "voltage_sag_min": 0.72,
            "latency_max_steps": 3, "imu_noise_scale": 1.8, "wheel_wear_pct": 4.0,
            "imu_mount_deg": 2.0, "sensor_dropout_pct": 5.0, "loop_jitter_pct": 20.0,
        }
    # default: "real_world"
    return {
        "ground_flatness_on": True, "ground_tilt_max_deg": 4.0,
        "rough_ground_on": True, "rough_amp_mm": 8.0, "variable_grip_on": True,
        "ramps_on": False, "bumps_on": False,
        "head_com_rand_on": True, "head_com_xy_std_mm": 10.0, "head_com_z_std_mm": 10.0,
        "head_mass_spread_pct": 15.0,
        "ball_imperfections_on": True, "ball_non_sphericity_pct": 0.8,
        "ball_dent_mm": 2.0, "ball_com_offset_mm": 8.0, "ball_mass_spread_pct": 20.0,
        "pushes_on": True, "push_max_n": 5.0, "push_interval_s": 4.5,
        "actuator_sensor_on": True, "voltage_sag_min": 0.80,
        "latency_max_steps": 2, "imu_noise_scale": 1.0, "wheel_wear_pct": 2.0,
            "imu_mount_deg": 1.0, "sensor_dropout_pct": 2.0, "loop_jitter_pct": 10.0,
    }


REWARD_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "alive": 1.0, "upright": 1.0, "ang_vel": 0.02, "action": 0.01,
        "action_rate": 0.05, "drift": 0.5, "ball_velocity": 1.0, "fall_penalty": 50.0,
    },
    "tight_hold": {
        "alive": 1.0, "upright": 1.2, "ang_vel": 0.03, "action": 0.01,
        "action_rate": 0.06, "drift": 1.5, "ball_velocity": 1.8, "fall_penalty": 60.0,
    },
    "smooth": {
        "alive": 1.0, "upright": 1.0, "ang_vel": 0.05, "action": 0.04,
        "action_rate": 0.15, "drift": 0.4, "ball_velocity": 0.9, "fall_penalty": 50.0,
    },
    "agile": {
        "alive": 1.0, "upright": 0.9, "ang_vel": 0.01, "action": 0.005,
        "action_rate": 0.02, "drift": 0.3, "ball_velocity": 0.5, "fall_penalty": 70.0,
    },
}


def apply_criteria_to_config(
    cfg: AppConfig,
    mission: str,
    criteria: Dict[str, Any],
    reward_preset: Optional[str] = None,
) -> AppConfig:
    """Translate wizard mission + robustness criteria into a concrete ``AppConfig``.

    Preserves structural robot geometry (including nominal head CoM offset).
    """
    out = cfg.copy()
    r = out.randomization
    t = out.terrain
    d = out.disturbance
    ep = out.episode

    # Mission
    if mission == "waypoint":
        ep.target_enabled = True
        ep.hold_spawn_position = True
        ep.target_x_m = DP.uniform(-1.5, 1.5, "m", -20, 20)
        ep.target_y_m = DP.uniform(-1.5, 1.5, "m", -20, 20)
    elif mission == "push_recovery":
        ep.target_enabled = False
        ep.hold_spawn_position = True
    else:  # "balance"
        ep.target_enabled = False
        ep.hold_spawn_position = True

    any_rand = any(
        bool(criteria.get(k, False))
        for k in ("ground_flatness_on", "head_com_rand_on", "ball_imperfections_on",
                  "pushes_on", "actuator_sensor_on", "rough_ground_on", "variable_grip_on")
    )
    t.off_ideal_nominal = not any_rand

    # 1. Ground flatness & terrain
    if criteria.get("ground_flatness_on", False):
        max_tilt = float(criteria.get("ground_tilt_max_deg", 0.0))
        t.ground_tilt_deg = (
            DP.uniform(0.0, max_tilt, "deg", 0.0, 20.0) if max_tilt > 0
            else DP.const(0.0, "deg", 0.0, 20.0)
        )
    else:
        t.ground_tilt_deg = DP.const(0.0, "deg", 0.0, 20.0)

    t.rough_heightfield = bool(criteria.get("rough_ground_on", False))
    t.rough_amplitude_m = max(0.001, float(criteria.get("rough_amp_mm", 8.0)) / 1000.0)
    t.variable_grip = bool(criteria.get("variable_grip_on", False))
    t.ramps = bool(criteria.get("ramps_on", False))
    t.bumps_stairs = bool(criteria.get("bumps_on", False))

    # 2. Head CoM uncertainty (relative to vertical axis of ball, around nominal offset)
    hm = float(out.robot.head_mass_kg)
    if criteria.get("head_com_rand_on", False):
        xy_m = max(0.0, float(criteria.get("head_com_xy_std_mm", 10.0)) / 1000.0)
        z_m = max(0.0, float(criteria.get("head_com_z_std_mm", 10.0)) / 1000.0)
        sp = max(0.0, float(criteria.get("head_mass_spread_pct", 15.0)) / 100.0)
        r.head.cog_dx_m = DP.normal(0.0, xy_m, "m", -0.06, 0.06) if xy_m > 0 else DP.const(0.0, "m", -0.06, 0.06)
        r.head.cog_dy_m = DP.normal(0.0, xy_m, "m", -0.06, 0.06) if xy_m > 0 else DP.const(0.0, "m", -0.06, 0.06)
        r.head.cog_dz_m = DP.normal(0.0, z_m, "m", -0.08, 0.08) if z_m > 0 else DP.const(0.0, "m", -0.08, 0.08)
        r.head.mass_kg = (
            DP.uniform(max(0.2, hm * (1.0 - sp)), hm * (1.0 + sp), "kg", 0.2, 20.0) if sp > 0
            else DP.const(hm, "kg", 0.2, 20.0)
        )
    else:
        r.head.cog_dx_m = DP.const(0.0, "m", -0.06, 0.06)
        r.head.cog_dy_m = DP.const(0.0, "m", -0.06, 0.06)
        r.head.cog_dz_m = DP.const(0.0, "m", -0.08, 0.08)
        r.head.mass_kg = DP.const(hm, "kg", 0.2, 20.0)

    # 3. Ball imperfections
    bm_nom = max(0.1, float(r.ball.mass_kg.nominal()))
    if criteria.get("ball_imperfections_on", False):
        ns = max(0.0, float(criteria.get("ball_non_sphericity_pct", 0.8)) / 100.0)
        dent = max(0.0, float(criteria.get("ball_dent_mm", 2.0)) / 1000.0)
        bcom = max(0.0, float(criteria.get("ball_com_offset_mm", 8.0)) / 1000.0)
        bsp = max(0.0, float(criteria.get("ball_mass_spread_pct", 20.0)) / 100.0)
        r.ball.non_sphericity = DP.uniform(0.0, ns, "frac", 0.0, 0.1) if ns > 0 else DP.const(0.0, "frac", 0.0, 0.1)
        r.ball.dent_depth_m = DP.uniform(0.0, dent, "m", 0.0, 0.02) if dent > 0 else DP.const(0.0, "m", 0.0, 0.02)
        r.ball.com_offset_m = DP.uniform(0.0, bcom, "m", 0.0, 0.03) if bcom > 0 else DP.const(0.0, "m", 0.0, 0.03)
        r.ball.mass_kg = (
            DP.uniform(max(0.05, bm_nom * (1.0 - bsp)), bm_nom * (1.0 + bsp), "kg", 0.05, 20.0) if bsp > 0
            else DP.const(bm_nom, "kg", 0.05, 20.0)
        )
    else:
        r.ball.non_sphericity = DP.const(0.0, "frac", 0.0, 0.1)
        r.ball.dent_depth_m = DP.const(0.0, "m", 0.0, 0.02)
        r.ball.com_offset_m = DP.const(0.0, "m", 0.0, 0.03)
        r.ball.mass_kg = DP.const(bm_nom, "kg", 0.05, 20.0)

    # 4. External pushes (always on for the push-recovery mission: that is what it trains)
    if criteria.get("pushes_on", False) or mission == "push_recovery":
        fmax = max(0.5, float(criteria.get("push_max_n", 5.0)))
        iv = max(0.5, float(criteria.get("push_interval_s", 4.5)))
        if mission == "push_recovery":            # harder and more often than the plain balance mission
            fmax, iv = max(6.0, 1.5 * fmax), max(1.0, 0.6 * iv)
        d.enabled = True
        d.target_body = "head"
        d.magnitude_n = DP.uniform(0.3 * fmax, fmax, "N", 0.0, 500.0)
        d.interval_s = DP.uniform(max(0.5, 0.6 * iv), 1.4 * iv, "s", 0.05, 600.0)
    else:
        d.enabled = False

    # 5. Actuator & sensor realism
    if criteria.get("actuator_sensor_on", False):
        vmin = min(1.0, max(0.4, float(criteria.get("voltage_sag_min", 0.80))))
        lat = max(0, int(criteria.get("latency_max_steps", 2)))
        ns_imu = max(0.0, float(criteria.get("imu_noise_scale", 1.0)))
        wear = max(0.0, float(criteria.get("wheel_wear_pct", 2.0)) / 100.0)
        r.actuators.voltage_torque_scale = DP.uniform(vmin, 1.05, "x", 0.1, 1.5)
        r.actuators.deadband_rads = DP.uniform(0.0, 0.10 * max(ns_imu, 0.5), "rad/s", 0.0, 2.0)
        r.actuators.latency_steps = DP.uniform(0.0, float(lat), "ctrl steps", 0, 10) if lat > 0 else DP.const(0.0, "ctrl steps", 0, 10)
        r.imu.orient_noise_std_rad = DP.uniform(0.002 * ns_imu, 0.008 * ns_imu, "rad", 0, 0.2)
        r.imu.gyro_noise_std_rads = DP.uniform(0.005 * ns_imu, 0.025 * ns_imu, "rad/s", 0, 1.0)
        r.imu.accel_noise_std_ms2 = DP.uniform(0.02 * ns_imu, 0.12 * ns_imu, "m/s^2", 0, 3.0)
        r.imu.encoder_noise_std_rads = DP.uniform(0.0, 0.05 * ns_imu, "rad/s", 0, 2.0)
        r.wheels.diameter_offset_frac = [
            DP.uniform(-wear, wear, "frac", -0.2, 0.2) if wear > 0 else DP.const(0.0, "frac", -0.2, 0.2)
            for _ in range(3)
        ]
        mt = max(0.0, float(criteria.get("imu_mount_deg", 0.0)))
        drop = max(0.0, float(criteria.get("sensor_dropout_pct", 0.0)) / 100.0)
        jit = max(0.0, float(criteria.get("loop_jitter_pct", 0.0)) / 100.0)
        r.imu.mount_tilt_deg = DP.uniform(0.0, mt, "deg", 0, 10) if mt > 0 else DP.const(0.0, "deg", 0, 10)
        r.imu.dropout_prob = DP.uniform(0.0, drop, "prob", 0, 0.5) if drop > 0 else DP.const(0.0, "prob", 0, 0.5)
        r.actuators.loop_jitter_prob = (DP.uniform(0.0, jit, "prob", 0, 0.5) if jit > 0
                                        else DP.const(0.0, "prob", 0, 0.5))
    else:
        r.actuators.voltage_torque_scale = DP.const(1.0, "x", 0.1, 1.5)
        r.actuators.deadband_rads = DP.const(0.0, "rad/s", 0.0, 2.0)
        r.actuators.latency_steps = DP.const(0.0, "ctrl steps", 0, 10)
        r.imu.orient_noise_std_rad = DP.const(0.0, "rad", 0, 0.2)
        r.imu.gyro_noise_std_rads = DP.const(0.0, "rad/s", 0, 1.0)
        r.imu.accel_noise_std_ms2 = DP.const(0.0, "m/s^2", 0, 3.0)
        r.imu.encoder_noise_std_rads = DP.const(0.0, "rad/s", 0, 2.0)
        r.wheels.diameter_offset_frac = [DP.const(0.0, "frac", -0.2, 0.2) for _ in range(3)]
        r.imu.mount_tilt_deg = DP.const(0.0, "deg", 0, 10)
        r.imu.dropout_prob = DP.const(0.0, "prob", 0, 0.5)
        r.actuators.loop_jitter_prob = DP.const(0.0, "prob", 0, 0.5)

    if reward_preset and reward_preset in REWARD_PRESETS:
        for k, val in REWARD_PRESETS[reward_preset].items():
            if hasattr(ep.reward, k):
                setattr(ep.reward, k, float(val))

    return out


# ============================================================================
# Persistent Wizard Session
# ============================================================================
@dataclass
class WizardSession:
    schema_version: int = WIZARD_SCHEMA_VERSION
    name: str = "My BB-8 Training Run"
    notes: str = ""
    created: str = field(default_factory=timestamp)
    updated: str = field(default_factory=timestamp)
    current_step: int = 0
    completed_steps: List[int] = field(default_factory=list)
    mission: str = "balance"                # "balance" | "waypoint" | "push_recovery"
    robustness_tier: str = "real_world"     # "ideal" | "mild" | "real_world" | "aggressive" | "custom"
    criteria: Dict[str, Any] = field(default_factory=lambda: default_criteria("real_world"))
    reward_preset: str = "balanced"
    training_session_dir: str = ""
    eval_history: List[Dict[str, Any]] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=lambda: default_config().to_dict())

    def to_dict(self) -> Dict[str, Any]:
        self.updated = timestamp()
        return dataclasses.asdict(self)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, path: str) -> "WizardSession":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        obj = cls()
        for fld in dataclasses.fields(cls):
            if fld.name in d:
                setattr(obj, fld.name, d[fld.name])
        # Merge criteria defaults so older wizard sessions stay forward-compatible
        merged = default_criteria(obj.robustness_tier if obj.robustness_tier != "custom" else "real_world")
        merged.update(obj.criteria or {})
        obj.criteria = merged
        return obj

    def to_app_config(self) -> AppConfig:
        return AppConfig.from_dict(self.config)


def wizard_sessions_dir(cfg: AppConfig) -> str:
    ws = ensure_workspace(cfg)
    d = os.path.join(ws, "wizard_sessions")
    os.makedirs(d, exist_ok=True)
    return d


def list_wizard_sessions(cfg: AppConfig) -> List[Tuple[str, Dict[str, Any]]]:
    """Return [(path, metadata_dict), ...] sorted newest first."""
    d = wizard_sessions_dir(cfg)
    out = []
    for fn in os.listdir(d):
        if not fn.endswith(".bb8wizard.json"):
            continue
        p = os.path.join(d, fn)
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            out.append((p, data))
        except Exception:
            continue
    out.sort(key=lambda item: item[1].get("updated", ""), reverse=True)
    return out


# ============================================================================
# Interactive 2D Top-Down Head CoM Offset Pad
# ============================================================================
class CoMOffsetPad(QtWidgets.QWidget):
    """Interactive top-down target pad for setting nominal Head CoM X/Y offset.

    +X (forward / BB-8 eye side) points UP on screen; +Y (left) points LEFT on screen,
    matching a natural top-down robot view.
    """

    offsetChanged = QtCore.Signal(float, float)  # (dx_m, dy_m)

    def __init__(self, max_offset_m: float = 0.06, parent=None):
        super().__init__(parent)
        self.max_offset_m = float(max_offset_m)
        self.dx_m = 0.0
        self.dy_m = 0.0
        self.rand_std_m = 0.0
        self._dragging = False
        self.setMinimumSize(210, 210)
        self.setMaximumSize(260, 260)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("Click or drag to offset the head unit's centre of mass.\n"
                        "Up = +X (front/eye side), Left = +Y (left side).")

    def set_offset(self, dx_m: float, dy_m: float, rand_std_m: Optional[float] = None) -> None:
        self.dx_m = max(-self.max_offset_m, min(self.max_offset_m, float(dx_m)))
        self.dy_m = max(-self.max_offset_m, min(self.max_offset_m, float(dy_m)))
        if rand_std_m is not None:
            self.rand_std_m = max(0.0, float(rand_std_m))
        self.update()

    def _to_px(self, dx_m: float, dy_m: float) -> Tuple[float, float]:
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = min(w, h) * 0.40
        px = cx - (dy_m / self.max_offset_m) * rad
        py = cy - (dx_m / self.max_offset_m) * rad
        return px, py

    def _from_px(self, px: float, py: float) -> Tuple[float, float]:
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = max(min(w, h) * 0.40, 1.0)
        dy_m = -(px - cx) / rad * self.max_offset_m
        dx_m = -(py - cy) / rad * self.max_offset_m
        # Clamp inside circle of radius max_offset_m
        r = math.hypot(dx_m, dy_m)
        if r > self.max_offset_m:
            dx_m *= self.max_offset_m / r
            dy_m *= self.max_offset_m / r
        return round(dx_m, 4), round(dy_m, 4)

    def mousePressEvent(self, e: QtGui.QMouseEvent):
        if e.button() == Qt.LeftButton:
            self._dragging = True
            self._apply_mouse(e.position())

    def mouseMoveEvent(self, e: QtGui.QMouseEvent):
        if self._dragging:
            self._apply_mouse(e.position())

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent):
        self._dragging = False

    def _apply_mouse(self, pos: QtCore.QPointF):
        dx, dy = self._from_px(pos.x(), pos.y())
        self.dx_m, self.dy_m = dx, dy
        self.update()
        self.offsetChanged.emit(dx, dy)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w * 0.5, h * 0.5
        rad = min(w, h) * 0.40

        # Background card
        p.fillRect(self.rect(), QtGui.QColor("#141922"))
        p.setPen(QtGui.QPen(QtGui.QColor("#2e3748"), 1.2))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)

        # Reference rings (20 mm, 40 mm, 60 mm)
        for frac, style in ((1.0, Qt.SolidLine), (2 / 3, Qt.DashLine), (1 / 3, Qt.DotLine)):
            p.setPen(QtGui.QPen(QtGui.QColor("#384357"), 1.0, style))
            r = rad * frac
            p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

        # Axes
        p.setPen(QtGui.QPen(QtGui.QColor("#4a566e"), 1.0))
        p.drawLine(int(cx - rad - 8), int(cy), int(cx + rad + 8), int(cy))
        p.drawLine(int(cx), int(cy - rad - 8), int(cx), int(cy + rad + 8))

        # Axis labels
        p.setPen(QtGui.QColor("#8b97ab"))
        fnt = p.font()
        fnt.setPointSize(8)
        p.setFont(fnt)
        p.drawText(QtCore.QRectF(cx - 32, cy - rad - 22, 64, 16), Qt.AlignCenter, "+X Front")
        p.drawText(QtCore.QRectF(cx - 24, cy + rad + 5, 48, 16), Qt.AlignCenter, "-X Back")
        p.drawText(QtCore.QRectF(4, cy - 8, 36, 16), Qt.AlignLeft, "+Y L")
        p.drawText(QtCore.QRectF(w - 40, cy - 8, 36, 16), Qt.AlignRight, "-Y R")

        # Ball vertical axis centre marker
        p.setBrush(QtGui.QColor("#35a7ff"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(cx, cy), 4.0, 4.0)

        # Offset vector & head CoM marker
        px, py = self._to_px(self.dx_m, self.dy_m)
        if self.rand_std_m > 0.0005:
            rr = (self.rand_std_m / self.max_offset_m) * rad
            p.setBrush(QtGui.QColor(255, 138, 31, 40))
            p.setPen(QtGui.QPen(QtGui.QColor(255, 138, 31, 130), 1.0, Qt.DashLine))
            p.drawEllipse(QtCore.QPointF(px, py), rr, rr)

        p.setPen(QtGui.QPen(QtGui.QColor("#ff8a1f"), 2.0))
        p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(px, py))

        p.setBrush(QtGui.QColor("#ff47b6"))
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.5))
        p.drawEllipse(QtCore.QPointF(px, py), 6.5, 6.5)


# ============================================================================
# Helper widgets
# ============================================================================
def _fspin(val: float, lo: float, hi: float, step: float = 0.01, dec: int = 3, suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _ispin(val: int, lo: int, hi: int, step: int = 1, suffix: str = "") -> QtWidgets.QSpinBox:
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(int(val))
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    sa.setWidget(widget)
    return sa


# ============================================================================
# Setup & Training Wizard Dialog
# ============================================================================
def _intro(html: str) -> QtWidgets.QLabel:
    """Step introduction: wraps to the page width (unwrapped rich text made pages scroll sideways)."""
    lbl = QtWidgets.QLabel(html)
    lbl.setWordWrap(True)
    return lbl


class SetupTrainingWizard(QtWidgets.QDialog):
    """Non-modal 8-step guided configuration, robustness, training, and export wizard."""

    def __init__(self, mw, session: Optional[WizardSession] = None, session_path: Optional[str] = None):
        super().__init__(mw)
        self.mw = mw
        self.setWindowTitle("BB-8 training setup wizard (simulator)")
        self.resize(1180, 790)
        self.setModal(False)

        self.session_path: Optional[str] = session_path
        if session is not None:
            self.session = session
        else:
            self.session = WizardSession(config=mw.cfg.to_dict())
            self._sync_criteria_from_config(mw.cfg)

        self.cfg: AppConfig = self.session.to_app_config()
        self._syncing = False
        self._eval_running = False

        self._build_ui()
        self._load_session_into_widgets()
        self._go_to_step(int(self.session.current_step))

        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(500)
        self._poll_timer.timeout.connect(self._refresh_training_status)
        self._poll_timer.start()

    def _sync_criteria_from_config(self, cfg: AppConfig) -> None:
        """Seed criteria dictionary from an existing AppConfig so nothing is lost on launch."""
        c = self.session.criteria
        t, r, d = cfg.terrain, cfg.randomization, cfg.disturbance
        gt_hi = float(t.ground_tilt_deg.high if t.ground_tilt_deg.mode == "uniform" else t.ground_tilt_deg.value)
        c["ground_flatness_on"] = gt_hi > 0.0 and not t.off_ideal_nominal
        c["ground_tilt_max_deg"] = gt_hi if gt_hi > 0 else 4.0
        c["rough_ground_on"] = bool(t.rough_heightfield)
        c["rough_amp_mm"] = round(t.rough_amplitude_m * 1000.0, 1)
        c["variable_grip_on"] = bool(t.variable_grip)
        c["ramps_on"] = bool(t.ramps)
        c["bumps_on"] = bool(t.bumps_stairs)
        c["head_com_rand_on"] = r.head.cog_dx_m.is_random() or r.head.cog_dy_m.is_random()
        c["head_com_xy_std_mm"] = round(max(r.head.cog_dx_m.std, r.head.cog_dy_m.std) * 1000.0, 1) or 10.0
        c["head_com_z_std_mm"] = round(r.head.cog_dz_m.std * 1000.0, 1) or 10.0
        c["pushes_on"] = bool(d.enabled)
        if d.magnitude_n.mode == "uniform":
            c["push_max_n"] = round(float(d.magnitude_n.high), 1)
        self.session.mission = "waypoint" if cfg.episode.target_enabled else "balance"

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top session bar
        top = QtWidgets.QFrame()
        top.setObjectName("card")
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(10, 6, 10, 6)
        self.lbl_session_title = QtWidgets.QLabel("Training setup wizard")
        self.lbl_session_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        tl.addWidget(self.lbl_session_title)
        self.lbl_saved = QtWidgets.QLabel("Unsaved session")
        self.lbl_saved.setObjectName("muted")
        tl.addWidget(self.lbl_saved)
        tl.addStretch(1)
        for text, fn, obj in (
            ("Save session", self.save_session, "primary"),
            ("Save As…", self.save_session_as, ""),
            ("Open session…", self.load_session_dialog, ""),
            ("New", self.new_session, ""),
        ):
            b = QtWidgets.QPushButton(text)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            tl.addWidget(b)
        root.addWidget(top)

        # Main split: left step rail + right pages
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(10)

        rail = QtWidgets.QVBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, len(WIZARD_STEPS))
        self.progress.setFormat("%v / %m steps done")
        rail.addWidget(self.progress)

        self.step_list = QtWidgets.QListWidget()
        self.step_list.setMinimumWidth(250)
        self.step_list.setMaximumWidth(280)
        for _, title in WIZARD_STEPS:
            self.step_list.addItem(title)
        self.step_list.currentRowChanged.connect(self._on_rail_row)
        rail.addWidget(self.step_list, 1)

        self.lbl_quick_summary = QtWidgets.QLabel()
        self.lbl_quick_summary.setWordWrap(True)
        self.lbl_quick_summary.setObjectName("muted")
        self.lbl_quick_summary.setStyleSheet("font-size: 11px; padding: 6px;")
        rail.addWidget(self.lbl_quick_summary)
        body.addLayout(rail)

        self.pages = QtWidgets.QStackedWidget()
        self.pages.addWidget(_scroll(self._page_welcome()))
        self.pages.addWidget(_scroll(self._page_geometry()))
        self.pages.addWidget(_scroll(self._page_head_com()))
        self.pages.addWidget(_scroll(self._page_actuators()))
        self.pages.addWidget(_scroll(self._page_robustness()))
        self.pages.addWidget(_scroll(self._page_rewards()))
        self.pages.addWidget(_scroll(self._page_training()))
        self.pages.addWidget(_scroll(self._page_export()))
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)

        # Bottom navigation bar
        nav = QtWidgets.QHBoxLayout()
        self.btn_back = QtWidgets.QPushButton("← Back")
        self.btn_back.clicked.connect(lambda: self._go_to_step(self.session.current_step - 1))
        nav.addWidget(self.btn_back)
        self.btn_apply = QtWidgets.QPushButton("Apply Changes to Simulator")
        self.btn_apply.setObjectName("important")
        self.btn_apply.setToolTip("Push all wizard settings into the main simulator & 3D viewport now")
        self.btn_apply.clicked.connect(self.apply_to_main_app)
        nav.addWidget(self.btn_apply)
        nav.addStretch(1)
        self.chk_step_done = QtWidgets.QCheckBox("Mark this step complete")
        self.chk_step_done.toggled.connect(self._toggle_step_done)
        nav.addWidget(self.chk_step_done)
        self.btn_next = QtWidgets.QPushButton("Next →")
        self.btn_next.setObjectName("accent")
        self.btn_next.clicked.connect(self._next_step)
        nav.addWidget(self.btn_next)
        root.addLayout(nav)

    # ------------------------------------------------------------ Step 1
    def _page_welcome(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        hdr = QtWidgets.QLabel(
            "<h2>Welcome to the BB-8 training setup wizard</h2>"
            "<p>Walk through configuring your robot, setting any <b>head unit centre-of-mass (CoM) offset</b>, "
            "choosing <b>training & robustness criteria</b> (randomized ground flatness, randomized head CoM offset "
            "relative to the ball's vertical axis, ball imperfections, pushes, sensor noise), training your RL policy, "
            "and exporting for the Jetson Nano.</p>"
            "<p><b>Take your time:</b> you can save your wizard session at any point and resume later.</p>"
        )
        hdr.setWordWrap(True)
        v.addWidget(hdr)

        g = QtWidgets.QGroupBox("Session details")
        f = QtWidgets.QFormLayout(g)
        self.ed_name = QtWidgets.QLineEdit(self.session.name)
        self.ed_name.textChanged.connect(self._on_meta_edited)
        f.addRow("Session / Run name", self.ed_name)
        self.ed_notes = QtWidgets.QPlainTextEdit(self.session.notes)
        self.ed_notes.setMaximumHeight(90)
        self.ed_notes.setPlaceholderText("Notes about your robot build, ball weight, head battery placement, goals…")
        self.ed_notes.textChanged.connect(self._on_meta_edited)
        f.addRow("Notes", self.ed_notes)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("Saved wizard sessions (resume where you left off)")
        gl = QtWidgets.QVBoxLayout(g2)
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setMaximumHeight(170)
        self.recent_list.itemDoubleClicked.connect(self._resume_selected_recent)
        gl.addWidget(self.recent_list)
        hl = QtWidgets.QHBoxLayout()
        b_res = QtWidgets.QPushButton("Resume selected session")
        b_res.setObjectName("primary")
        b_res.clicked.connect(self._resume_selected_recent)
        b_ref = QtWidgets.QPushButton("↻ Refresh List")
        b_ref.clicked.connect(self._refresh_recent_sessions)
        b_def = QtWidgets.QPushButton("Reset to Factory Robot Defaults")
        b_def.clicked.connect(self._reset_to_factory)
        hl.addWidget(b_res)
        hl.addWidget(b_ref)
        hl.addStretch(1)
        hl.addWidget(b_def)
        gl.addLayout(hl)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 2
    def _page_geometry(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 2 — Robot & Ball Geometry</h3>"
            "<p>Match the simulator to your physical ball and 3-omniwheel drive frame. "
            "Click <b>Apply Changes to Simulator</b> anytime to preview in the 3D viewport.</p>"
        ))
        g = QtWidgets.QGroupBox("Ball")
        f = QtWidgets.QFormLayout(g)
        self.sp_ball_diam = _fspin(self.cfg.robot.ball_radius_m * 200.0, 10.0, 100.0, 1.0, 1, "cm")
        self.sp_ball_diam.valueChanged.connect(self._on_geom_changed)
        f.addRow("Ball outer diameter", self.sp_ball_diam)
        self.sp_ball_mass = _fspin(self.cfg.randomization.ball.mass_kg.nominal(), 0.2, 15.0, 0.1, 2, "kg")
        self.sp_ball_mass.valueChanged.connect(self._on_geom_changed)
        f.addRow("Ball mass (nominal)", self.sp_ball_mass)
        self.sp_ball_inertia = _fspin(self.cfg.robot.ball_inertia_factor, 0.35, 0.67, 0.01, 3)
        self.sp_ball_inertia.setToolTip("0.40 = solid sphere, 0.667 = thin hollow shell, ~0.62 = styrofoam + epoxy shell")
        self.sp_ball_inertia.valueChanged.connect(self._on_geom_changed)
        f.addRow("Ball inertia factor k (I = k·m·R²)", self.sp_ball_inertia)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("Omniwheel Contact Frame")
        f = QtWidgets.QFormLayout(g2)
        zl = QtWidgets.QHBoxLayout()
        self.sl_zenith = QtWidgets.QSlider(Qt.Horizontal)
        self.sl_zenith.setRange(150, 550)
        self.lbl_zenith = QtWidgets.QLabel("31.0°")
        self.lbl_zenith.setMinimumWidth(48)
        self.sl_zenith.valueChanged.connect(self._on_geom_changed)
        zl.addWidget(self.sl_zenith, 1)
        zl.addWidget(self.lbl_zenith)
        f.addRow("Wheel zenith angle (from top pole)", zl)
        self.sp_wheel_diam = _fspin(self.cfg.robot.wheel_diameter_m * 1000.0, 20.0, 150.0, 1.0, 1, "mm")
        self.sp_wheel_diam.valueChanged.connect(self._on_geom_changed)
        f.addRow("Omniwheel diameter", self.sp_wheel_diam)
        self.ed_azimuths = QtWidgets.QLineEdit("0, 120, 240")
        self.ed_azimuths.editingFinished.connect(self._on_geom_changed)
        f.addRow("Wheel azimuth angles [deg]", self.ed_azimuths)
        self.cb_omni_model = QtWidgets.QComboBox()
        self.cb_omni_model.addItem("Virtual Jacobian (Fast — recommended for RL training)", "virtual")
        self.cb_omni_model.addItem("Multi-Roller Contact (High fidelity, ~4× slower)", "roller")
        self.cb_omni_model.currentIndexChanged.connect(self._on_geom_changed)
        f.addRow("Omniwheel physics model", self.cb_omni_model)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 3
    def _page_head_com(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 3 — Head Unit & Centre-of-Mass (CoM) Offset</h3>"
            "<p>Real BB-8 heads are rarely perfectly symmetric — batteries, Jetson boards, or eyes shift the "
            "centre of mass off the vertical axis of the ball. Set your head's nominal CoM offset below; both the "
            "MuJoCo physics and the classical warm-start teacher will automatically account for it.</p>"
        ))

        top = QtWidgets.QHBoxLayout()
        # Left: interactive 2D CoM pad
        pad_box = QtWidgets.QGroupBox("Top-down Head CoM Map (click or drag)")
        pl = QtWidgets.QVBoxLayout(pad_box)
        self.com_pad = CoMOffsetPad(max_offset_m=0.06)
        self.com_pad.offsetChanged.connect(self._on_com_pad_moved)
        pl.addWidget(self.com_pad, 0, Qt.AlignCenter)
        btn_row = QtWidgets.QHBoxLayout()
        for label, dx_mm, dy_mm in (("Center (0,0)", 0, 0), ("Front +15mm", 15, 0), ("Side +15mm", 0, 15)):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, x=dx_mm, y=dy_mm: self._set_com_mm(x, y))
            btn_row.addWidget(b)
        pl.addLayout(btn_row)
        top.addWidget(pad_box)

        # Right: exact numeric fields + equilibrium readout
        num_box = QtWidgets.QGroupBox("Head Mass && CoM Coordinates")
        f = QtWidgets.QFormLayout(num_box)
        self.sp_head_mass = _fspin(self.cfg.robot.head_mass_kg, 0.2, 20.0, 0.05, 2, "kg")
        self.sp_head_mass.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("Head total mass", self.sp_head_mass)
        self.sp_head_cog_z = _fspin(self.cfg.robot.head_cog_height_m * 1000.0, 0.0, 400.0, 5.0, 1, "mm")
        self.sp_head_cog_z.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("CoM height above ball top (Z)", self.sp_head_cog_z)
        self.sp_head_com_x = _fspin(0.0, -60.0, 60.0, 1.0, 1, "mm")
        self.sp_head_com_x.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("CoM offset X (+front / -back)", self.sp_head_com_x)
        self.sp_head_com_y = _fspin(0.0, -60.0, 60.0, 1.0, 1, "mm")
        self.sp_head_com_y.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("CoM offset Y (+left / -right)", self.sp_head_com_y)
        self.sp_head_radius = _fspin(self.cfg.robot.head_radius_m * 1000.0, 50.0, 350.0, 5.0, 1, "mm")
        self.sp_head_radius.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("Head radius (half the width)", self.sp_head_radius)
        self.sp_head_dome = _fspin(0.0, 0.0, 400.0, 5.0, 1, "mm")
        self.sp_head_dome.setSpecialValueText("auto")
        self.sp_head_dome.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("Dome height", self.sp_head_dome)
        self.sp_head_collar = _fspin(0.0, 0.0, 300.0, 5.0, 1, "mm")
        self.sp_head_collar.setSpecialValueText("auto")
        self.sp_head_collar.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("Lower (cylindrical) part height", self.sp_head_collar)
        self.sp_head_clear = _fspin(0.0, 0.0, 100.0, 1.0, 1, "mm")
        self.sp_head_clear.valueChanged.connect(self._on_com_spin_changed)
        f.addRow("Extra gap above the ball", self.sp_head_clear)
        irow = QtWidgets.QHBoxLayout()
        self.sp_head_I = []
        for lbl in ("Ixx", "Iyy", "Izz"):
            sp_ = _fspin(0.0, 0.0, 2.0, 0.001, 5, "")
            sp_.setSpecialValueText(f"{lbl} auto")
            sp_.setMinimumWidth(60)
            sp_.setToolTip("Head inertia about its CoM. Leave all three on 'auto' to estimate it from mass and size; "
                           "enter measured values (bifilar pendulum) for a more accurate model.")
            sp_.valueChanged.connect(self._on_com_spin_changed)
            self.sp_head_I.append(sp_)
            irow.addWidget(sp_)
        f.addRow("Head inertia [kg·m²]", irow)

        self.lbl_com_readout = QtWidgets.QLabel()
        self.lbl_com_readout.setWordWrap(True)
        self.lbl_com_readout.setStyleSheet("padding: 8px; border-radius: 6px; font-weight: 600;")
        f.addRow("Equilibrium lean", self.lbl_com_readout)

        self.btn_toggle_cog_3d = QtWidgets.QPushButton("Show CoG && vertical axis in the 3D view")
        self.btn_toggle_cog_3d.setCheckable(True)
        self.btn_toggle_cog_3d.toggled.connect(self._toggle_cog_overlay_in_main)
        f.addRow("", self.btn_toggle_cog_3d)
        top.addWidget(num_box, 1)
        v.addLayout(top)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 4
    def _page_actuators(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 4 — Motors, IMU & Control Loop</h3>"
            "<p>Configure the stepper motors, driver microstepping, IMU mounting height, and control loop rate "
            "to match your Jetson Nano / hardware setup.</p>"
        ))
        g = QtWidgets.QGroupBox("Stepper Motors && Drivers (JK42HS40 + TMC2208)")
        f = QtWidgets.QFormLayout(g)
        self.sp_torque = _fspin(self.cfg.robot.stepper_holding_torque_nm, 0.05, 3.0, 0.01, 3, "N·m")
        self.sp_torque.valueChanged.connect(self._on_act_changed)
        f.addRow("Holding torque", self.sp_torque)
        self.cb_microsteps = QtWidgets.QComboBox()
        for ms in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            self.cb_microsteps.addItem(f"1/{ms}", ms)
        self.cb_microsteps.currentIndexChanged.connect(self._on_act_changed)
        f.addRow("Microstepping", self.cb_microsteps)
        self.sp_max_speed = _fspin(self.cfg.robot.stepper_max_speed_rads, 5.0, 200.0, 1.0, 1, "rad/s")
        self.sp_max_speed.valueChanged.connect(self._on_act_changed)
        f.addRow("Max wheel speed", self.sp_max_speed)
        self.cb_action_mode = QtWidgets.QComboBox()
        self.cb_action_mode.addItem("Stepper Velocity / Step-Rate (recommended)", "velocity")
        self.cb_action_mode.addItem("Motor Torque [N·m]", "torque")
        self.cb_action_mode.currentIndexChanged.connect(self._on_act_changed)
        f.addRow("Action mode", self.cb_action_mode)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("IMU && Timing")
        f = QtWidgets.QFormLayout(g2)
        self.sp_imu_z = _fspin(self.cfg.robot.imu_height_m * 1000.0, 0.0, 350.0, 5.0, 1, "mm")
        self.sp_imu_z.valueChanged.connect(self._on_act_changed)
        f.addRow("IMU height above ball top", self.sp_imu_z)
        self.sp_ctrl_hz = _fspin(self.cfg.robot.control_hz, 20.0, 500.0, 10.0, 0, "Hz")
        self.sp_ctrl_hz.valueChanged.connect(self._on_act_changed)
        f.addRow("Control loop rate", self.sp_ctrl_hz)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 5
    def _page_robustness(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 5 — Training Mission & Robustness Criteria</h3>"
            "<p>Choose what the robot should optimize for and how tough the training environment should be. "
            "Each robustness criterion directly configures domain randomization, terrain flatness, and head CoM "
            "uncertainty — and with <b>Automatic Curriculum</b> enabled, the robot learns smoothly from easy to hard.</p>"
        ))

        # Mission & Tier bar
        top_g = QtWidgets.QGroupBox("Mission && Overall Robustness Preset")
        tf = QtWidgets.QFormLayout(top_g)
        self.cb_mission = QtWidgets.QComboBox()
        self.cb_mission.addItem("Stationary Balance & Drift Hold", "balance")
        self.cb_mission.addItem("Waypoint Driving & Navigation", "waypoint")
        self.cb_mission.addItem("Push-Recovery & Disturbance Rejection", "push_recovery")
        self.cb_mission.currentIndexChanged.connect(self._on_criteria_changed)
        tf.addRow("Primary mission", self.cb_mission)

        tier_row = QtWidgets.QHBoxLayout()
        self._tier_btns: Dict[str, QtWidgets.QPushButton] = {}
        for key, lbl in (
            ("ideal", "Ideal (No Rand)"),
            ("mild", "Mild"),
            ("real_world", "Real-World ★"),
            ("aggressive", "Aggressive"),
        ):
            b = QtWidgets.QPushButton(lbl)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self._apply_tier(k))
            self._tier_btns[key] = b
            tier_row.addWidget(b)
        tf.addRow("Robustness preset", tier_row)
        v.addWidget(top_g)

        # Criterion 1: Ground Flatness & Terrain
        g_gnd = QtWidgets.QGroupBox("1. Ground Flatness && Terrain Variability")
        gf = QtWidgets.QFormLayout(g_gnd)
        self.chk_ground_flat = QtWidgets.QCheckBox("Randomize floor slope / flatness every episode")
        self.chk_ground_flat.toggled.connect(self._on_criteria_changed)
        gf.addRow(self.chk_ground_flat)
        self.sp_ground_tilt = _fspin(4.0, 0.0, 15.0, 0.5, 1, "deg max")
        self.sp_ground_tilt.valueChanged.connect(self._on_criteria_changed)
        gf.addRow("Max random floor slope", self.sp_ground_tilt)
        self.chk_rough = QtWidgets.QCheckBox("Procedural uneven / wavy ground (heightfield)")
        self.chk_rough.toggled.connect(self._on_criteria_changed)
        gf.addRow(self.chk_rough)
        self.sp_rough_mm = _fspin(8.0, 1.0, 40.0, 1.0, 1, "mm peak-to-peak")
        self.sp_rough_mm.valueChanged.connect(self._on_criteria_changed)
        gf.addRow("Surface roughness amplitude", self.sp_rough_mm)
        tr_row = QtWidgets.QHBoxLayout()
        self.chk_var_grip = QtWidgets.QCheckBox("Variable grip tiles")
        self.chk_ramps = QtWidgets.QCheckBox("Minor ramps")
        self.chk_bumps = QtWidgets.QCheckBox("Speed bumps / cables")
        for cb in (self.chk_var_grip, self.chk_ramps, self.chk_bumps):
            cb.toggled.connect(self._on_criteria_changed)
            tr_row.addWidget(cb)
        gf.addRow("Extra surface features", tr_row)
        v.addWidget(g_gnd)

        # Criterion 2: Head CoM Uncertainty
        g_com = QtWidgets.QGroupBox("2. Randomized Head CoM Offset (relative to vertical axis of ball)")
        cf = QtWidgets.QFormLayout(g_com)
        self.chk_head_com_rand = QtWidgets.QCheckBox("Randomize head CoM X/Y/Z && mass around nominal every episode")
        self.chk_head_com_rand.toggled.connect(self._on_criteria_changed)
        cf.addRow(self.chk_head_com_rand)
        self.sp_hcom_xy = _fspin(10.0, 0.0, 40.0, 1.0, 1, "mm (1σ)")
        self.sp_hcom_xy.valueChanged.connect(self._on_criteria_changed)
        cf.addRow("Horizontal CoM uncertainty (X/Y)", self.sp_hcom_xy)
        self.sp_hcom_z = _fspin(10.0, 0.0, 50.0, 1.0, 1, "mm (1σ)")
        self.sp_hcom_z.valueChanged.connect(self._on_criteria_changed)
        cf.addRow("Vertical CoM uncertainty (Z)", self.sp_hcom_z)
        self.sp_hmass_sp = _fspin(15.0, 0.0, 50.0, 1.0, 0, "% ±")
        self.sp_hmass_sp.valueChanged.connect(self._on_criteria_changed)
        cf.addRow("Head mass variation", self.sp_hmass_sp)
        v.addWidget(g_com)

        # Criterion 3: Ball Imperfections
        g_ball = QtWidgets.QGroupBox("3. Ball Imperfections (hand-coated / uneven sphere)")
        bf = QtWidgets.QFormLayout(g_ball)
        self.chk_ball_imp = QtWidgets.QCheckBox("Randomize ball shape, dents, internal CoM && mass")
        self.chk_ball_imp.toggled.connect(self._on_criteria_changed)
        bf.addRow(self.chk_ball_imp)
        self.sp_ball_ns = _fspin(0.8, 0.0, 5.0, 0.2, 2, "% stretch")
        self.sp_ball_ns.valueChanged.connect(self._on_criteria_changed)
        bf.addRow("Non-sphericity (ellipsoidal)", self.sp_ball_ns)
        self.sp_ball_dent = _fspin(2.0, 0.0, 15.0, 0.5, 1, "mm max")
        self.sp_ball_dent.valueChanged.connect(self._on_criteria_changed)
        bf.addRow("Surface dents / bumps", self.sp_ball_dent)
        self.sp_ball_com = _fspin(8.0, 0.0, 25.0, 1.0, 1, "mm max")
        self.sp_ball_com.valueChanged.connect(self._on_criteria_changed)
        bf.addRow("Ball CoM offset |d|", self.sp_ball_com)
        self.sp_bmass_sp = _fspin(20.0, 0.0, 50.0, 2.0, 0, "% ±")
        self.sp_bmass_sp.valueChanged.connect(self._on_criteria_changed)
        bf.addRow("Ball mass variation", self.sp_bmass_sp)
        v.addWidget(g_ball)

        # Criterion 4: External Pushes
        g_push = QtWidgets.QGroupBox("4. External Pushes && Disturbances")
        pf = QtWidgets.QFormLayout(g_push)
        self.chk_pushes = QtWidgets.QCheckBox("Apply random intermittent pushes to the head")
        self.chk_pushes.toggled.connect(self._on_criteria_changed)
        pf.addRow(self.chk_pushes)
        self.sp_push_n = _fspin(5.0, 0.5, 30.0, 0.5, 1, "N max")
        self.sp_push_n.valueChanged.connect(self._on_criteria_changed)
        pf.addRow("Peak push force", self.sp_push_n)
        self.sp_push_iv = _fspin(4.5, 0.5, 20.0, 0.5, 1, "s avg")
        self.sp_push_iv.valueChanged.connect(self._on_criteria_changed)
        pf.addRow("Average interval", self.sp_push_iv)
        v.addWidget(g_push)

        # Criterion 5: Actuator & Sensor Realism
        g_act = QtWidgets.QGroupBox("5. Actuator, Battery && IMU Sensor Realism")
        af = QtWidgets.QFormLayout(g_act)
        self.chk_act_sens = QtWidgets.QCheckBox("Simulate battery voltage sag, command latency, IMU noise && wheel wear")
        self.chk_act_sens.toggled.connect(self._on_criteria_changed)
        af.addRow(self.chk_act_sens)
        self.sp_vsag = _fspin(0.80, 0.4, 1.0, 0.05, 2, "× min torque")
        self.sp_vsag.valueChanged.connect(self._on_criteria_changed)
        af.addRow("Min battery voltage torque scale", self.sp_vsag)
        self.sp_latency = _ispin(2, 0, 6, 1, "ctrl steps")
        self.sp_latency.valueChanged.connect(self._on_criteria_changed)
        af.addRow("Max command latency", self.sp_latency)
        self.sp_imu_scale = _fspin(1.0, 0.0, 4.0, 0.1, 1, "× nominal")
        self.sp_imu_scale.valueChanged.connect(self._on_criteria_changed)
        af.addRow("IMU & encoder noise scale", self.sp_imu_scale)
        self.sp_wear = _fspin(2.0, 0.0, 10.0, 0.5, 1, "% ±")
        self.sp_wear.valueChanged.connect(self._on_criteria_changed)
        af.addRow("Asymmetric wheel diameter wear", self.sp_wear)
        self.sp_mount = _fspin(1.0, 0.0, 5.0, 0.25, 2, "deg max")
        self.sp_mount.setToolTip("The IMU board is never perfectly level: a constant tilt error per episode")
        self.sp_mount.valueChanged.connect(self._on_criteria_changed)
        af.addRow("IMU mounting tilt", self.sp_mount)
        self.sp_dropout = _fspin(2.0, 0.0, 20.0, 0.5, 1, "% of samples")
        self.sp_dropout.setToolTip("I2C hiccups: sometimes the IMU / encoder data is the previous sample again")
        self.sp_dropout.valueChanged.connect(self._on_criteria_changed)
        af.addRow("Stale sensor samples", self.sp_dropout)
        self.sp_jitter = _fspin(10.0, 0.0, 50.0, 1.0, 0, "% of steps")
        self.sp_jitter.setToolTip("The Jetson's control loop is sometimes a little late or early (one physics step)")
        self.sp_jitter.valueChanged.connect(self._on_criteria_changed)
        af.addRow("Control loop timing jitter", self.sp_jitter)
        v.addWidget(g_act)

        # 6. Parameter uncertainty: every value +-%
        g_unc = QtWidgets.QGroupBox("6. Parameter Uncertainty — every value you entered ± %")
        uf = QtWidgets.QFormLayout(g_unc)
        unc_note = QtWidgets.QLabel(
            "On a share of the episodes <b>every</b> value from steps 2-4 (sizes, masses, CoM, motor data) and the "
            "centre of every range above is shifted by a random ± percent. Your measurements are never exact - "
            "this teaches the robot not to depend on them. Training needs clearly more steps (plan 1.5-2x). "
            "<b>Can be changed while training runs</b>; it applies from the next episodes.")
        unc_note.setWordWrap(True)
        unc_note.setObjectName("muted")
        uf.addRow(unc_note)
        self.sp_unc_pct = _fspin(0.0, 0.0, 30.0, 0.5, 1, "% ±")
        self.sp_unc_pct.setSpecialValueText("off")
        self.sp_unc_frac = _fspin(30.0, 0.0, 100.0, 5.0, 0, "% of episodes")
        self.sp_unc_start = _ispin(0, 0, 2_000_000_000, 100_000, "steps")
        self.chk_unc_geom = QtWidgets.QCheckBox("Include sizes and angles (ball, wheels, zenith, head)")
        for w_ in (self.sp_unc_pct, self.sp_unc_frac, self.sp_unc_start):
            w_.valueChanged.connect(self._on_uncertainty_changed)
        self.chk_unc_geom.toggled.connect(self._on_uncertainty_changed)
        uf.addRow("Uncertainty", self.sp_unc_pct)
        uf.addRow("Applied to", self.sp_unc_frac)
        uf.addRow("Start after", self.sp_unc_start)
        uf.addRow(self.chk_unc_geom)
        self.lbl_unc_live = QtWidgets.QLabel("")
        self.lbl_unc_live.setObjectName("muted")
        uf.addRow(self.lbl_unc_live)
        v.addWidget(g_unc)

        # Live preview of resulting settings
        g_prev = QtWidgets.QGroupBox("Resulting Training Environment Preview")
        pl = QtWidgets.QVBoxLayout(g_prev)
        self.lbl_criteria_preview = QtWidgets.QLabel()
        self.lbl_criteria_preview.setWordWrap(True)
        self.lbl_criteria_preview.setObjectName("muted")
        pl.addWidget(self.lbl_criteria_preview)
        v.addWidget(g_prev)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 6
    def _page_rewards(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 6 — Episode & Reward Shaping</h3>"
            "<p>Select a reward style for how the robot balances, or fine-tune individual weights.</p>"
        ))
        g = QtWidgets.QGroupBox("Episode Rules")
        f = QtWidgets.QFormLayout(g)
        self.sp_ep_s = _fspin(self.cfg.episode.max_episode_s, 5.0, 120.0, 5.0, 0, "s")
        self.sp_ep_s.valueChanged.connect(self._on_reward_changed)
        f.addRow("Episode duration", self.sp_ep_s)
        self.sp_fall_deg = _fspin(self.cfg.episode.fall_tilt_deg, 10.0, 60.0, 1.0, 0, "deg")
        self.sp_fall_deg.valueChanged.connect(self._on_reward_changed)
        f.addRow("Fall tilt threshold", self.sp_fall_deg)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("Reward Profile")
        f2 = QtWidgets.QFormLayout(g2)
        prow = QtWidgets.QHBoxLayout()
        for key, lbl in (
            ("balanced", "Balanced ★"),
            ("tight_hold", "Tight Position Hold"),
            ("smooth", "Smooth && Quiet"),
            ("agile", "Fast Recovery"),
        ):
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _=False, k=key: self._apply_reward_preset(k))
            prow.addWidget(b)
        f2.addRow("Quick profile", prow)
        self.sp_rw: Dict[str, QtWidgets.QDoubleSpinBox] = {}
        for attr, lbl, hi, step in (
            ("upright", "Upright posture bonus", 10.0, 0.1),
            ("drift", "Drift penalty (distance from spawn)", 10.0, 0.1),
            ("ball_velocity", "Cruising speed penalty", 10.0, 0.1),
            ("action_rate", "Smoothness (action change penalty)", 2.0, 0.01),
            ("fall_penalty", "Fall penalty", 200.0, 5.0),
        ):
            sp = _fspin(getattr(self.cfg.episode.reward, attr), 0.0, hi, step, 3)
            sp.valueChanged.connect(self._on_reward_changed)
            self.sp_rw[attr] = sp
            f2.addRow(lbl, sp)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 7
    def _page_training(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 7 — Training Plan & Live Execution</h3>"
            "<p>Review your training plan, apply settings to the simulator, and start training right here. "
            "You can pause, save your wizard session, and come back later at any time.</p>"
        ))
        g = QtWidgets.QGroupBox("Training Configuration")
        f = QtWidgets.QFormLayout(g)
        self.cb_algo = QtWidgets.QComboBox()
        self.cb_algo.addItems(["PPO", "SAC"])
        self.cb_algo.currentTextChanged.connect(self._on_train_cfg_changed)
        f.addRow("Algorithm", self.cb_algo)
        self.ed_layers = QtWidgets.QLineEdit("64, 64")
        self.ed_layers.editingFinished.connect(self._on_train_cfg_changed)
        f.addRow("MLP hidden layers", self.ed_layers)
        self.chk_warm = QtWidgets.QCheckBox("Behaviour-cloning warm start + DAgger (strongly recommended)")
        self.chk_warm.toggled.connect(self._on_train_cfg_changed)
        f.addRow(self.chk_warm)
        self.chk_curr = QtWidgets.QCheckBox("Automatic curriculum (ramps robustness difficulty 0 → 1 as survival improves)")
        self.chk_curr.toggled.connect(self._on_train_cfg_changed)
        f.addRow(self.chk_curr)

        ts_row = QtWidgets.QHBoxLayout()
        self.sp_steps = _ispin(self.cfg.training.total_timesteps, 10_000, 50_000_000, 100_000, "steps")
        self.sp_steps.valueChanged.connect(self._on_train_cfg_changed)
        ts_row.addWidget(self.sp_steps, 1)
        for lbl, val in (("200k", 200_000), ("1.5M", 1_500_000), ("3M ★", 3_000_000), ("6M", 6_000_000)):
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _=False, n=val: self.sp_steps.setValue(n))
            ts_row.addWidget(b)
        f.addRow("Total timesteps", ts_row)
        self.sp_envs = _ispin(self.cfg.training.n_envs, 1, 32, 1, "envs")
        self.sp_envs.valueChanged.connect(self._on_train_cfg_changed)
        f.addRow("Parallel environments", self.sp_envs)
        self.cb_cpu = QtWidgets.QComboBox()
        self.cb_cpu.addItems(["25%", "50%", "75%", "100%"])
        self.cb_cpu.currentTextChanged.connect(self._on_train_cfg_changed)
        f.addRow("CPU governor", self.cb_cpu)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("Run && Monitor Training")
        gl = QtWidgets.QVBoxLayout(g2)
        brow = QtWidgets.QHBoxLayout()
        self.btn_w_start = QtWidgets.QPushButton("▶ Apply && Start Training")
        self.btn_w_start.setObjectName("accent")
        self.btn_w_start.clicked.connect(self._start_training)
        self.btn_w_pause = QtWidgets.QPushButton("Pause")
        self.btn_w_pause.clicked.connect(self.mw.pause_training)
        self.btn_w_resume = QtWidgets.QPushButton("Resume")
        self.btn_w_resume.clicked.connect(self.mw.resume_training)
        self.btn_w_stop = QtWidgets.QPushButton("Stop")
        self.btn_w_stop.setObjectName("important")
        self.btn_w_stop.clicked.connect(self.mw.stop_training)
        for b in (self.btn_w_start, self.btn_w_pause, self.btn_w_resume, self.btn_w_stop):
            brow.addWidget(b)
        gl.addLayout(brow)
        self.w_train_prog = QtWidgets.QProgressBar()
        self.w_train_prog.setFormat("%v / %m steps")
        gl.addWidget(self.w_train_prog)
        self.lbl_w_train_status = QtWidgets.QLabel("Status: Idle — press 'Apply & Start Training' when ready.")
        self.lbl_w_train_status.setObjectName("muted")
        gl.addWidget(self.lbl_w_train_status)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------ Step 8
    def _page_export(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_intro(
            "<h3>Step 8 — Robustness Evaluation & Deployment Export</h3>"
            "<p>Test your trained policy (or classical baseline) across multiple real-world stress conditions "
            "before exporting to ONNX, zero-dependency C++, or a complete Jetson Nano package.</p>"
        ))

        g = QtWidgets.QGroupBox("Multi-Condition Robustness Check")
        gl = QtWidgets.QVBoxLayout(g)
        erow = QtWidgets.QHBoxLayout()
        self.cb_eval_policy = QtWidgets.QComboBox()
        self.cb_eval_policy.addItem("Best trained policy (best_policy.onnx)", "best")
        self.cb_eval_policy.addItem("Behaviour-cloned warm-start policy (bc_policy.onnx)", "bc")
        self.cb_eval_policy.addItem("Classical controller (baseline)", "classical")
        erow.addWidget(QtWidgets.QLabel("Policy to test:"))
        erow.addWidget(self.cb_eval_policy, 1)
        self.btn_run_eval = QtWidgets.QPushButton("▶ Run 4-Scenario Robustness Test")
        self.btn_run_eval.setObjectName("primary")
        self.btn_run_eval.clicked.connect(self._run_robustness_eval)
        erow.addWidget(self.btn_run_eval)
        gl.addLayout(erow)

        self.eval_table = QtWidgets.QTableWidget(0, 5)
        self.eval_table.setHorizontalHeaderLabels(["Scenario", "Survival", "Falls", "Max Tilt", "Verdict"])
        self.eval_table.horizontalHeader().setStretchLastSection(True)
        self.eval_table.setMinimumHeight(165)
        gl.addWidget(self.eval_table)
        v.addWidget(g)

        g2 = QtWidgets.QGroupBox("Export && Deploy")
        grid = QtWidgets.QGridLayout(g2)
        exports = (
            ("Export Best Policy (.onnx)", self.mw.export_best_onnx),
            ("Export C++ Policy (.h / .cpp)", self.mw.export_cpp),
            ("Export Jetson Package (.zip)", self.mw.export_jetson_package),
            ("Export Full Experiment Bundle (.zip)", self.mw.export_bundle),
            ("Open Hardware Bring-up Wizard…", self.mw.open_bringup_wizard),
            ("Save final wizard session", self.save_session),
        )
        for i, (txt, fn) in enumerate(exports):
            b = QtWidgets.QPushButton(txt)
            if i == 2:
                b.setObjectName("accent")
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        v.addWidget(g2)
        v.addStretch(1)
        return w

    # -------------------------------------------------------- Data binding
    def _load_session_into_widgets(self) -> None:
        self._syncing = True
        try:
            s = self.session
            self.cfg = s.to_app_config()
            rc = self.cfg.robot
            c = s.criteria
            self.ed_name.setText(s.name)
            self.ed_notes.setPlainText(s.notes)
            # Step 2
            self.sp_ball_diam.setValue(rc.ball_radius_m * 200.0)
            self.sp_ball_mass.setValue(self.cfg.randomization.ball.mass_kg.nominal())
            self.sp_ball_inertia.setValue(rc.ball_inertia_factor)
            self.sl_zenith.setValue(int(round(rc.zenith_angle_deg * 10)))
            self.lbl_zenith.setText(f"{rc.zenith_angle_deg:.1f}°")
            self.sp_wheel_diam.setValue(rc.wheel_diameter_m * 1000.0)
            self.ed_azimuths.setText(", ".join(f"{a:g}" for a in rc.wheel_azimuths_deg))
            self.cb_omni_model.setCurrentIndex(0 if rc.omniwheel_model == "virtual" else 1)
            # Step 3
            self.sp_head_mass.setValue(rc.head_mass_kg)
            self.sp_head_cog_z.setValue(rc.head_cog_height_m * 1000.0)
            self.sp_head_com_x.setValue(rc.head_cog_offset_x_m * 1000.0)
            self.sp_head_com_y.setValue(rc.head_cog_offset_y_m * 1000.0)
            self.sp_head_radius.setValue(rc.head_radius_m * 1000.0)
            # Step 4
            self.sp_torque.setValue(rc.stepper_holding_torque_nm)
            idx_ms = self.cb_microsteps.findData(rc.tmc2208_microsteps)
            if idx_ms >= 0:
                self.cb_microsteps.setCurrentIndex(idx_ms)
            self.sp_max_speed.setValue(rc.stepper_max_speed_rads)
            self.cb_action_mode.setCurrentIndex(0 if self.cfg.network.action_mode == "velocity" else 1)
            self.sp_imu_z.setValue(rc.imu_height_m * 1000.0)
            self.sp_ctrl_hz.setValue(rc.control_hz)
            # Step 5
            idx_m = self.cb_mission.findData(s.mission)
            if idx_m >= 0:
                self.cb_mission.setCurrentIndex(idx_m)
            for k, b in self._tier_btns.items():
                b.setChecked(k == s.robustness_tier)
            self.chk_ground_flat.setChecked(bool(c.get("ground_flatness_on", True)))
            self.sp_ground_tilt.setValue(float(c.get("ground_tilt_max_deg", 4.0)))
            self.chk_rough.setChecked(bool(c.get("rough_ground_on", True)))
            self.sp_rough_mm.setValue(float(c.get("rough_amp_mm", 8.0)))
            self.chk_var_grip.setChecked(bool(c.get("variable_grip_on", True)))
            self.chk_ramps.setChecked(bool(c.get("ramps_on", False)))
            self.chk_bumps.setChecked(bool(c.get("bumps_on", False)))
            self.chk_head_com_rand.setChecked(bool(c.get("head_com_rand_on", True)))
            self.sp_hcom_xy.setValue(float(c.get("head_com_xy_std_mm", 10.0)))
            self.sp_hcom_z.setValue(float(c.get("head_com_z_std_mm", 10.0)))
            self.sp_hmass_sp.setValue(float(c.get("head_mass_spread_pct", 15.0)))
            self.chk_ball_imp.setChecked(bool(c.get("ball_imperfections_on", True)))
            self.sp_ball_ns.setValue(float(c.get("ball_non_sphericity_pct", 0.8)))
            self.sp_ball_dent.setValue(float(c.get("ball_dent_mm", 2.0)))
            self.sp_ball_com.setValue(float(c.get("ball_com_offset_mm", 8.0)))
            self.sp_bmass_sp.setValue(float(c.get("ball_mass_spread_pct", 20.0)))
            self.chk_pushes.setChecked(bool(c.get("pushes_on", True)))
            self.sp_push_n.setValue(float(c.get("push_max_n", 5.0)))
            self.sp_push_iv.setValue(float(c.get("push_interval_s", 4.5)))
            self.chk_act_sens.setChecked(bool(c.get("actuator_sensor_on", True)))
            self.sp_vsag.setValue(float(c.get("voltage_sag_min", 0.80)))
            self.sp_latency.setValue(int(c.get("latency_max_steps", 2)))
            self.sp_imu_scale.setValue(float(c.get("imu_noise_scale", 1.0)))
            self.sp_wear.setValue(float(c.get("wheel_wear_pct", 2.0)))
            self.sp_mount.setValue(float(c.get("imu_mount_deg", 1.0)))
            self.sp_dropout.setValue(float(c.get("sensor_dropout_pct", 2.0)))
            self.sp_jitter.setValue(float(c.get("loop_jitter_pct", 10.0)))
            u = self.cfg.uncertainty
            self.sp_unc_pct.setValue(u.percent)
            self.sp_unc_frac.setValue(u.episode_fraction * 100.0)
            self.sp_unc_start.setValue(u.start_after_steps)
            self.chk_unc_geom.setChecked(u.include_geometry)
            self.sp_head_dome.setValue(rc.head_dome_height_m * 1000.0)
            self.sp_head_collar.setValue(rc.head_collar_height_m * 1000.0)
            self.sp_head_clear.setValue(rc.head_clearance_m * 1000.0)
            for sp_, val in zip(self.sp_head_I, rc.head_inertia_kgm2):
                sp_.setValue(val)
            # Step 6
            self.sp_ep_s.setValue(self.cfg.episode.max_episode_s)
            self.sp_fall_deg.setValue(self.cfg.episode.fall_tilt_deg)
            for attr, sp in self.sp_rw.items():
                sp.setValue(getattr(self.cfg.episode.reward, attr))
            # Step 7
            self.cb_algo.setCurrentText(self.cfg.training.algorithm)
            self.ed_layers.setText(", ".join(str(x) for x in self.cfg.network.hidden_layers))
            self.chk_warm.setChecked(self.cfg.training.warm_start == "bc_classical")
            self.chk_curr.setChecked(bool(self.cfg.training.curriculum))
            self.sp_steps.setValue(int(self.cfg.training.total_timesteps))
            self.sp_envs.setValue(int(self.cfg.training.n_envs))
            self.cb_cpu.setCurrentText(f"{self.cfg.resources.cpu_percent}%")
            # Step 8
            self._populate_eval_table(s.eval_history)
        finally:
            self._syncing = False
        self._update_com_visuals()
        self._update_criteria_preview()
        self._refresh_recent_sessions()
        self._refresh_rail()

    def _on_meta_edited(self) -> None:
        if self._syncing:
            return
        self.session.name = self.ed_name.text().strip() or "BB-8 Training Run"
        self.session.notes = self.ed_notes.toPlainText()
        self.lbl_session_title.setText(self.session.name)

    def _on_geom_changed(self) -> None:
        if self._syncing:
            return
        rc = self.cfg.robot
        rc.ball_radius_m = self.sp_ball_diam.value() / 200.0
        bm = self.sp_ball_mass.value()
        old_dp = self.cfg.randomization.ball.mass_kg
        nom = old_dp.nominal()
        # move the whole mass distribution to the new nominal, keeping its randomization range
        self.cfg.randomization.ball.mass_kg = (_scale_dp(old_dp, bm / nom) if nom > 1e-9
                                               else DP.const(bm, "kg", 0.05, 20.0))
        rc.ball_inertia_factor = self.sp_ball_inertia.value()
        rc.zenith_angle_deg = self.sl_zenith.value() / 10.0
        self.lbl_zenith.setText(f"{rc.zenith_angle_deg:.1f}°")
        rc.wheel_diameter_m = self.sp_wheel_diam.value() / 1000.0
        try:
            vals = [float(x) for x in self.ed_azimuths.text().replace(";", ",").split(",") if x.strip()]
            if len(vals) == 3:
                rc.wheel_azimuths_deg = vals
        except ValueError:
            pass
        rc.omniwheel_model = self.cb_omni_model.currentData() or "virtual"
        self._update_com_visuals()
        self._sync_session_config()

    def _set_com_mm(self, x_mm: float, y_mm: float) -> None:
        self._syncing = True
        self.sp_head_com_x.setValue(x_mm)
        self.sp_head_com_y.setValue(y_mm)
        self._syncing = False
        self._on_com_spin_changed()

    def _on_com_pad_moved(self, dx_m: float, dy_m: float) -> None:
        self._syncing = True
        self.sp_head_com_x.setValue(dx_m * 1000.0)
        self.sp_head_com_y.setValue(dy_m * 1000.0)
        self._syncing = False
        self._on_com_spin_changed()

    def _on_com_spin_changed(self) -> None:
        if self._syncing:
            return
        rc = self.cfg.robot
        rc.head_mass_kg = self.sp_head_mass.value()
        rc.head_cog_height_m = self.sp_head_cog_z.value() / 1000.0
        rc.head_cog_offset_x_m = self.sp_head_com_x.value() / 1000.0
        rc.head_cog_offset_y_m = self.sp_head_com_y.value() / 1000.0
        rc.head_radius_m = self.sp_head_radius.value() / 1000.0
        rc.head_dome_height_m = self.sp_head_dome.value() / 1000.0
        rc.head_collar_height_m = self.sp_head_collar.value() / 1000.0
        rc.head_clearance_m = self.sp_head_clear.value() / 1000.0
        rc.head_inertia_kgm2 = [sp_.value() for sp_ in self.sp_head_I]
        self._update_com_visuals()
        self._sync_session_config()

    def _update_com_visuals(self) -> None:
        rc = self.cfg.robot
        dx, dy = rc.head_cog_offset_x_m, rc.head_cog_offset_y_m
        rand_std = (self.sp_hcom_xy.value() / 1000.0) if self.chk_head_com_rand.isChecked() else 0.0
        self.com_pad.set_offset(dx, dy, rand_std_m=rand_std)
        r_mm = math.hypot(dx, dy) * 1000.0
        ang_deg = math.degrees(math.atan2(dy, dx)) if r_mm > 0.05 else 0.0
        pitch_eq, roll_eq = rc.head_cog_equilibrium_tilt_rad()
        self.lbl_com_readout.setText(
            f"Offset |d| = {r_mm:.1f} mm @ {ang_deg:+.0f}°  |  "
            f"Static balance lean: pitch {math.degrees(pitch_eq):+.2f}°, roll {math.degrees(roll_eq):+.2f}°"
        )

    def _toggle_cog_overlay_in_main(self, on: bool) -> None:
        if hasattr(self.mw, "_set_overlay"):
            self.mw._set_overlay("cog", on)
            if hasattr(self.mw, "overlay_actions") and "cog" in self.mw.overlay_actions:
                self.mw.overlay_actions["cog"].setChecked(on)

    def _on_act_changed(self) -> None:
        if self._syncing:
            return
        rc = self.cfg.robot
        rc.stepper_holding_torque_nm = self.sp_torque.value()
        rc.tmc2208_microsteps = int(self.cb_microsteps.currentData() or 16)
        rc.stepper_max_speed_rads = self.sp_max_speed.value()
        self.cfg.network.action_mode = self.cb_action_mode.currentData() or "velocity"
        rc.imu_height_m = self.sp_imu_z.value() / 1000.0
        rc.control_hz = self.sp_ctrl_hz.value()
        self._sync_session_config()

    def _apply_tier(self, tier: str) -> None:
        self.session.robustness_tier = tier
        self.session.criteria = default_criteria(tier)
        self._syncing = True
        try:
            for k, b in self._tier_btns.items():
                b.setChecked(k == tier)
            c = self.session.criteria
            self.chk_ground_flat.setChecked(c["ground_flatness_on"])
            self.sp_ground_tilt.setValue(c["ground_tilt_max_deg"])
            self.chk_rough.setChecked(c["rough_ground_on"])
            self.sp_rough_mm.setValue(c["rough_amp_mm"])
            self.chk_var_grip.setChecked(c["variable_grip_on"])
            self.chk_ramps.setChecked(c["ramps_on"])
            self.chk_bumps.setChecked(c["bumps_on"])
            self.chk_head_com_rand.setChecked(c["head_com_rand_on"])
            self.sp_hcom_xy.setValue(c["head_com_xy_std_mm"])
            self.sp_hcom_z.setValue(c["head_com_z_std_mm"])
            self.sp_hmass_sp.setValue(c["head_mass_spread_pct"])
            self.chk_ball_imp.setChecked(c["ball_imperfections_on"])
            self.sp_ball_ns.setValue(c["ball_non_sphericity_pct"])
            self.sp_ball_dent.setValue(c["ball_dent_mm"])
            self.sp_ball_com.setValue(c["ball_com_offset_mm"])
            self.sp_bmass_sp.setValue(c["ball_mass_spread_pct"])
            self.chk_pushes.setChecked(c["pushes_on"])
            self.sp_push_n.setValue(c["push_max_n"])
            self.sp_push_iv.setValue(c["push_interval_s"])
            self.chk_act_sens.setChecked(c["actuator_sensor_on"])
            self.sp_vsag.setValue(c["voltage_sag_min"])
            self.sp_latency.setValue(c["latency_max_steps"])
            self.sp_imu_scale.setValue(c["imu_noise_scale"])
            self.sp_wear.setValue(c["wheel_wear_pct"])
            self.sp_mount.setValue(c.get("imu_mount_deg", 0.0))
            self.sp_dropout.setValue(c.get("sensor_dropout_pct", 0.0))
            self.sp_jitter.setValue(c.get("loop_jitter_pct", 0.0))
        finally:
            self._syncing = False
        self._on_criteria_changed(mark_custom=False)

    def _on_criteria_changed(self, *_, mark_custom: bool = True) -> None:
        if self._syncing:
            return
        if mark_custom:
            self.session.robustness_tier = "custom"
            for b in self._tier_btns.values():
                b.setChecked(False)
        self.session.mission = self.cb_mission.currentData() or "balance"
        self.session.criteria = {
            "ground_flatness_on": self.chk_ground_flat.isChecked(),
            "ground_tilt_max_deg": self.sp_ground_tilt.value(),
            "rough_ground_on": self.chk_rough.isChecked(),
            "rough_amp_mm": self.sp_rough_mm.value(),
            "variable_grip_on": self.chk_var_grip.isChecked(),
            "ramps_on": self.chk_ramps.isChecked(),
            "bumps_on": self.chk_bumps.isChecked(),
            "head_com_rand_on": self.chk_head_com_rand.isChecked(),
            "head_com_xy_std_mm": self.sp_hcom_xy.value(),
            "head_com_z_std_mm": self.sp_hcom_z.value(),
            "head_mass_spread_pct": self.sp_hmass_sp.value(),
            "ball_imperfections_on": self.chk_ball_imp.isChecked(),
            "ball_non_sphericity_pct": self.sp_ball_ns.value(),
            "ball_dent_mm": self.sp_ball_dent.value(),
            "ball_com_offset_mm": self.sp_ball_com.value(),
            "ball_mass_spread_pct": self.sp_bmass_sp.value(),
            "pushes_on": self.chk_pushes.isChecked(),
            "push_max_n": self.sp_push_n.value(),
            "push_interval_s": self.sp_push_iv.value(),
            "actuator_sensor_on": self.chk_act_sens.isChecked(),
            "voltage_sag_min": self.sp_vsag.value(),
            "latency_max_steps": self.sp_latency.value(),
            "imu_noise_scale": self.sp_imu_scale.value(),
            "wheel_wear_pct": self.sp_wear.value(),
            "imu_mount_deg": self.sp_mount.value(),
            "sensor_dropout_pct": self.sp_dropout.value(),
            "loop_jitter_pct": self.sp_jitter.value(),
        }
        self.cfg = apply_criteria_to_config(self.cfg, self.session.mission, self.session.criteria)
        self._update_com_visuals()
        self._update_criteria_preview()
        self._sync_session_config()

    def _on_uncertainty_changed(self, *_) -> None:
        if self._syncing:
            return
        u = self.cfg.uncertainty
        u.percent, u.episode_fraction = self.sp_unc_pct.value(), self.sp_unc_frac.value() / 100.0
        u.start_after_steps, u.include_geometry = self.sp_unc_start.value(), self.chk_unc_geom.isChecked()
        if self.mw.trainer.running:              # live: straight to the running training
            self.mw.set_uncertainty(u.percent, u.episode_fraction, u.include_geometry, u.start_after_steps)
            self.lbl_unc_live.setText(f"Sent to the running training: ±{u.percent:g} % on "
                                      f"{u.episode_fraction * 100:.0f} % of episodes.")
        else:
            self.lbl_unc_live.setText("")
        self._update_criteria_preview()
        self._sync_session_config()

    def _update_criteria_preview(self) -> None:
        t, r, d = self.cfg.terrain, self.cfg.randomization, self.cfg.disturbance
        lines = [
            f"• Ground slope: {t.ground_tilt_deg.describe()}  |  Rough heightfield: "
            f"{f'ON ({t.rough_amplitude_m*1000:.1f} mm)' if t.rough_heightfield else 'OFF'}  |  "
            f"Grip tiles: {'ON' if t.variable_grip else 'OFF'}",
            f"• Head CoM uncertainty: dx={r.head.cog_dx_m.describe()}, dy={r.head.cog_dy_m.describe()}, "
            f"dz={r.head.cog_dz_m.describe()}  |  Mass: {r.head.mass_kg.describe()}",
            f"• Ball: mass={r.ball.mass_kg.describe()}, non-sphericity={r.ball.non_sphericity.describe()}, "
            f"dents={r.ball.dent_depth_m.describe()}, CoM={r.ball.com_offset_m.describe()}",
            f"• Pushes: {f'ON ({d.magnitude_n.describe()} every {d.interval_s.describe()})' if d.enabled else 'OFF'}",
            f"• Actuators: voltage={r.actuators.voltage_torque_scale.describe()}, "
            f"latency={r.actuators.latency_steps.describe()}, loop jitter={r.actuators.loop_jitter_prob.describe()}",
            f"• IMU: mounting tilt={r.imu.mount_tilt_deg.describe()}, stale samples={r.imu.dropout_prob.describe()}",
            (f"• Parameter uncertainty: ±{self.cfg.uncertainty.percent:g} % of every value on "
             f"{self.cfg.uncertainty.episode_fraction * 100:.0f} % of episodes"
             + (f", from {self.cfg.uncertainty.start_after_steps:,} steps" if self.cfg.uncertainty.start_after_steps
                else "") if self.cfg.uncertainty.percent > 0 else "• Parameter uncertainty: off"),
        ]
        self.lbl_criteria_preview.setText("\n".join(lines))

    def _apply_reward_preset(self, preset: str) -> None:
        self.session.reward_preset = preset
        vals = REWARD_PRESETS[preset]
        self._syncing = True
        for k, val in vals.items():
            if hasattr(self.cfg.episode.reward, k):
                setattr(self.cfg.episode.reward, k, val)
            if k in self.sp_rw:
                self.sp_rw[k].setValue(val)
        self._syncing = False
        self._sync_session_config()

    def _on_reward_changed(self) -> None:
        if self._syncing:
            return
        self.cfg.episode.max_episode_s = self.sp_ep_s.value()
        self.cfg.episode.fall_tilt_deg = self.sp_fall_deg.value()
        for attr, sp in self.sp_rw.items():
            setattr(self.cfg.episode.reward, attr, sp.value())
        self._sync_session_config()

    def _on_train_cfg_changed(self) -> None:
        if self._syncing:
            return
        tc = self.cfg.training
        tc.algorithm = self.cb_algo.currentText()
        try:
            layers = [int(x) for x in self.ed_layers.text().replace(";", ",").split(",") if x.strip()]
            if layers and all(1 <= x <= 4096 for x in layers):
                self.cfg.network.hidden_layers = layers
        except ValueError:
            pass
        tc.warm_start = "bc_classical" if self.chk_warm.isChecked() else "none"
        tc.curriculum = self.chk_curr.isChecked()
        tc.total_timesteps = self.sp_steps.value()
        tc.n_envs = self.sp_envs.value()
        self.cfg.resources.cpu_percent = int(self.cb_cpu.currentText().rstrip("%"))
        self._sync_session_config()

    def _sync_session_config(self) -> None:
        self.session.config = self.cfg.to_dict()
        rc = self.cfg.robot
        self.lbl_quick_summary.setText(
            f"<b>Current summary</b><br>"
            f"Ball: Ø {rc.ball_radius_m*200:.0f} cm<br>"
            f"Head CoM offset: ({rc.head_cog_offset_x_m*1000:+.0f}, {rc.head_cog_offset_y_m*1000:+.0f}) mm<br>"
            f"Tier: {self.session.robustness_tier}<br>"
            f"Steps: {self.cfg.training.total_timesteps:,}"
        )

    # ------------------------------------------------------------ Navigation
    def _on_rail_row(self, row: int) -> None:
        if 0 <= row < len(WIZARD_STEPS) and row != self.session.current_step:
            self._go_to_step(row)

    def _go_to_step(self, idx: int) -> None:
        idx = max(0, min(len(WIZARD_STEPS) - 1, int(idx)))
        self.session.current_step = idx
        self.pages.setCurrentIndex(idx)
        self.step_list.blockSignals(True)
        self.step_list.setCurrentRow(idx)
        self.step_list.blockSignals(False)
        self.btn_back.setEnabled(idx > 0)
        self.btn_next.setText("Finish && Save ✓" if idx == len(WIZARD_STEPS) - 1 else "Next →")
        self.chk_step_done.blockSignals(True)
        self.chk_step_done.setChecked(idx in self.session.completed_steps)
        self.chk_step_done.blockSignals(False)
        self._refresh_rail()
        self._autosave()

    def _next_step(self) -> None:
        cur = self.session.current_step
        if cur not in self.session.completed_steps:
            self.session.completed_steps.append(cur)
        if cur < len(WIZARD_STEPS) - 1:
            self._go_to_step(cur + 1)
        else:
            self.apply_to_main_app()
            self.save_session()
            self._refresh_rail()

    def _toggle_step_done(self, on: bool) -> None:
        cur = self.session.current_step
        if on and cur not in self.session.completed_steps:
            self.session.completed_steps.append(cur)
        elif not on and cur in self.session.completed_steps:
            self.session.completed_steps.remove(cur)
        self._refresh_rail()
        self._autosave()

    def _refresh_rail(self) -> None:
        self.progress.setValue(len(set(self.session.completed_steps)))
        for i, (_, title) in enumerate(WIZARD_STEPS):
            it = self.step_list.item(i)
            if i in self.session.completed_steps:
                prefix, col = "✔ ", "#3ccf7e"
            elif i == self.session.current_step:
                prefix, col = "● ", "#ff8a1f"
            else:
                prefix, col = "○ ", "#9aa5b8"
            it.setText(prefix + title)
            it.setForeground(QtGui.QColor(col))

    # ---------------------------------------------------- Session Save/Load
    def _autosave(self) -> None:
        try:
            self._sync_session_config()
            p = self.session_path or os.path.join(wizard_sessions_dir(self.cfg), "_autosave.bb8wizard.json")
            self.session.save(p)
            self.lbl_saved.setText(f"Auto-saved {os.path.basename(p)}")
        except Exception:
            pass

    def save_session(self) -> Optional[str]:
        self._sync_session_config()
        if not self.session_path or os.path.basename(self.session_path) == "_autosave.bb8wizard.json":
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.session.name.strip()) or "wizard"
            self.session_path = os.path.join(wizard_sessions_dir(self.cfg), f"{safe}_{timestamp()}.bb8wizard.json")
        self.session.save(self.session_path)
        self.lbl_saved.setText(f"Saved: {os.path.basename(self.session_path)}")
        self._refresh_recent_sessions()
        if hasattr(self.mw, "log"):
            self.mw.log(f"Wizard session saved -> {self.session_path}")
        return self.session_path

    def save_session_as(self) -> Optional[str]:
        d = wizard_sessions_dir(self.cfg)
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Wizard Session", os.path.join(d, f"{self.session.name.replace(' ', '_')}.bb8wizard.json"),
            "BB-8 Wizard Session (*.bb8wizard.json);;JSON (*.json)"
        )
        if not p:
            return None
        if not p.endswith(".json"):
            p += ".bb8wizard.json"
        self.session_path = p
        return self.save_session()

    def load_session_dialog(self) -> None:
        d = wizard_sessions_dir(self.cfg)
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Wizard Session", d, "BB-8 Wizard Session (*.bb8wizard.json *.json)"
        )
        if p:
            self.load_session_file(p)

    def load_session_file(self, path: str) -> None:
        self.session = WizardSession.load(path)
        self.session_path = path
        self._load_session_into_widgets()
        self._go_to_step(self.session.current_step)
        self.lbl_saved.setText(f"Loaded: {os.path.basename(path)}")

    def new_session(self) -> None:
        self.session = WizardSession(config=default_config().to_dict())
        self.session_path = None
        self._load_session_into_widgets()
        self._go_to_step(0)
        self.lbl_saved.setText("New session")

    def _reset_to_factory(self) -> None:
        self.cfg = default_config()
        self.session.config = self.cfg.to_dict()
        self.session.robustness_tier = "real_world"
        self.session.criteria = default_criteria("real_world")
        self._load_session_into_widgets()

    def _refresh_recent_sessions(self) -> None:
        self.recent_list.clear()
        for p, meta in list_wizard_sessions(self.cfg):
            name = meta.get("name", os.path.basename(p))
            step = int(meta.get("current_step", 0)) + 1
            done = len(set(meta.get("completed_steps", [])))
            upd = meta.get("updated", "")
            it = QtWidgets.QListWidgetItem(f"{name}  —  step {step}/{len(WIZARD_STEPS)} ({done} done)  [{upd}]")
            it.setData(Qt.UserRole, p)
            self.recent_list.addItem(it)

    def _resume_selected_recent(self) -> None:
        it = self.recent_list.currentItem()
        if it is not None:
            p = it.data(Qt.UserRole)
            if p and os.path.isfile(p):
                self.load_session_file(p)

    # ------------------------------------------------- Main app integration
    def apply_to_main_app(self) -> None:
        """Push the wizard's full configuration into MainWindow and rebuild the sim."""
        self._sync_session_config()
        self.mw.cfg = self.cfg.copy()
        self.mw.cfg.model_type = "bb8"
        if hasattr(self.mw, "_rebuild_config_ui"):
            self.mw._rebuild_config_ui()
        if hasattr(self.mw, "rebuild_sim"):
            self.mw.rebuild_sim()
        if hasattr(self.mw, "update_viewport_badges"):
            self.mw.update_viewport_badges()
        if hasattr(self.mw, "log"):
            rc = self.cfg.robot
            self.mw.log(
                f"Wizard config applied: Head CoM offset=({rc.head_cog_offset_x_m*1000:+.1f}, "
                f"{rc.head_cog_offset_y_m*1000:+.1f}) mm, tier={self.session.robustness_tier}"
            )
        self._autosave()

    def _start_training(self) -> None:
        self.apply_to_main_app()
        if not self.mw.trainer.running:
            self.mw.start_training()
            if self.mw.trainer.session_dir:
                self.session.training_session_dir = self.mw.trainer.session_dir
                self._autosave()
        self._refresh_training_status()

    def _refresh_training_status(self) -> None:
        running = self.mw.trainer.running
        self.btn_w_start.setEnabled(not running)
        self.btn_w_pause.setEnabled(running)
        self.btn_w_resume.setEnabled(running)
        self.btn_w_stop.setEnabled(running)
        if hasattr(self.mw, "progress"):
            self.w_train_prog.setMaximum(max(1, self.mw.progress.maximum()))
            self.w_train_prog.setValue(self.mw.progress.value())
        if hasattr(self.mw, "train_lbl"):
            self.lbl_w_train_status.setText(f"Status: {self.mw.train_lbl.text()}")

    # ------------------------------------------------- Robustness Evaluation
    def _run_robustness_eval(self) -> None:
        if self._eval_running:
            return
        self._eval_running = True
        self.btn_run_eval.setEnabled(False)
        self.btn_run_eval.setText("Evaluating…")
        QtWidgets.QApplication.processEvents()
        try:
            from classical_controller import controller_from_config
            from rl_onnx_cpp_engine import PolicyRunner, evaluate_policy

            self.apply_to_main_app()
            choice = self.cb_eval_policy.currentData() or "classical"
            ws = ensure_workspace(self.cfg, task=True)
            policy_fn = None
            if choice == "best" and os.path.isfile(os.path.join(ws, "best_policy.onnx")):
                policy_fn = PolicyRunner(onnx_path=os.path.join(ws, "best_policy.onnx"))
            elif choice == "bc" and os.path.isfile(os.path.join(ws, "bc_policy.onnx")):
                policy_fn = PolicyRunner(onnx_path=os.path.join(ws, "bc_policy.onnx"))
            else:
                policy_fn = controller_from_config(self.cfg)
                choice = "classical"

            scenarios = [
                ("Nominal (configured robot)", self._scenario_cfg("nominal")),
                ("Sloped Floor (+3° tilt)", self._scenario_cfg("slope")),
                ("Extra Head CoM (+12 mm)", self._scenario_cfg("com")),
                ("External Pushes (4 N)", self._scenario_cfg("push")),
            ]
            results = []
            for label, scfg in scenarios:
                ev = evaluate_policy(policy_fn, scfg, episodes=2, seed=42, difficulty=1.0, max_seconds=12.0)
                surv_pct = 100.0 * ev["mean_survival_s"] / max(ev["max_episode_s"], 1e-6)
                verdict = "PASS" if (ev["falls"] == 0 and surv_pct >= 95.0) else ("WARN" if surv_pct >= 60.0 else "FAIL")
                results.append({
                    "policy": choice,
                    "scenario": label,
                    "survival": f"{ev['mean_survival_s']:.1f} / {ev['max_episode_s']:.0f} s ({surv_pct:.0f}%)",
                    "falls": f"{ev['falls']} / {ev['episodes']}",
                    "max_tilt": f"{ev['mean_max_tilt_deg']:.1f}°",
                    "verdict": verdict,
                })
                self._populate_eval_table(results)
                QtWidgets.QApplication.processEvents()
            self.session.eval_history = results
            self._autosave()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Evaluation error", str(e))
        finally:
            self._eval_running = False
            self.btn_run_eval.setEnabled(True)
            self.btn_run_eval.setText("▶ Run 4-Scenario Robustness Test")

    def _scenario_cfg(self, kind: str) -> AppConfig:
        c = apply_robustness_preset(self.cfg, "ideal")
        c.terrain.off_ideal_nominal = False
        if kind == "slope":
            c.terrain.ground_tilt_deg = DP.const(3.0, "deg", 0.0, 20.0)
        elif kind == "com":
            c.randomization.head.cog_dx_m = DP.const(0.012, "m", -0.06, 0.06)
        elif kind == "push":
            c.disturbance.enabled = True
            c.disturbance.magnitude_n = DP.const(4.0, "N", 0.0, 500.0)
            c.disturbance.interval_s = DP.const(3.0, "s", 0.05, 600.0)
        return c

    def _populate_eval_table(self, rows: List[Dict[str, Any]]) -> None:
        self.eval_table.setRowCount(len(rows))
        colors = {"PASS": "#3ccf7e", "WARN": "#ff8a1f", "FAIL": "#e5484d"}
        for r, item in enumerate(rows):
            for c_idx, key in enumerate(("scenario", "survival", "falls", "max_tilt", "verdict")):
                it = QtWidgets.QTableWidgetItem(str(item.get(key, "")))
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if key == "verdict":
                    it.setForeground(QtGui.QColor(colors.get(item.get(key, ""), "#e2e7f0")))
                self.eval_table.setItem(r, c_idx, it)
        self.eval_table.resizeColumnsToContents()

    def closeEvent(self, event):
        self._poll_timer.stop()
        self._autosave()
        super().closeEvent(event)
