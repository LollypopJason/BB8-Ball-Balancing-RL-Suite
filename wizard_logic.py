"""
wizard_logic.py
===============

The non-GUI part of the training setup wizard: its steps, the robustness criteria presets, how criteria map onto
the configuration, and wizard sessions (save / load). Pure Python, unit-testable. Split out of setup_wizard.py.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config_and_distributions import DP, AppConfig, default_config, ensure_workspace, timestamp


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
