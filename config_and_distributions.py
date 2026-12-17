"""
config_and_distributions.py
===========================

Foundation layer of the BB-8 RL Suite & Deployment Studio.

Contents
--------
* ``DistributionParameter``  - Constant / Uniform / Normal sampler used by every
  randomisable quantity (re-sampled on every episode reset).
* Hierarchical dataclass configuration (robot geometry, domain randomisation,
  terrain, disturbances, episode/waypoints, network, training, resources, viewer).
* Observation / action channel specification shared by the Gym env, the ONNX/C++
  exporters and the Jetson deployment code (single source of truth for ordering,
  physical units and normalisation scales).
* JSON (de)serialisation and timestamped experiment-bundle ZIP packaging.
* Dark / Light Qt stylesheets and matching PyQtGraph palettes.

This module has **no** dependency on MuJoCo, Qt or PyTorch so it can be imported
by headless training workers and unit tests.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import json
import math
import os
import typing
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

APP_NAME = "BB-8 RL Suite & Deployment Studio"
APP_VERSION = "1.0.0"
CONFIG_SCHEMA_VERSION = 3       # bump + add a step to CONFIG_MIGRATIONS whenever a saved field changes meaning

# ----------------------------------------------------------------------------
# Hardware ground-truth constants (datasheet values, used as defaults)
# ----------------------------------------------------------------------------
STEPPER_MODEL = "JK42HS40-1704-83AF"
STEPPER_HOLDING_TORQUE_NM = 0.41
STEPPER_RATED_CURRENT_A = 1.7
STEPPER_FULL_STEPS_PER_REV = 200
STEPPER_ROTOR_INERTIA_KGM2 = 54e-7  # 54 g*cm^2 (typical 40 mm NEMA17)
DEFAULT_WHEEL_DIAMETER_M = 0.058
DEFAULT_ZENITH_DEG = 31.0
DEFAULT_WHEEL_AZIMUTHS_DEG = (0.0, 120.0, 240.0)
GRAVITY = 9.81


# ============================================================================
# 1. Statistical distribution engine
# ============================================================================
DIST_MODES = ("constant", "uniform", "normal")


@dataclass
class DistributionParameter:
    """A scalar that is either constant or drawn from U(low, high) / N(mean, std).

    Every randomised quantity in the suite is one of these. ``sample`` is called
    on *every* episode reset (manual or automatic after a fall).

    ``nominal()`` returns the deterministic "ideal physics" value (constant value,
    uniform mid-point or normal mean) used when the *Off (Ideal Nominal Physics)*
    preset is active.
    """

    mode: str = "constant"
    value: float = 0.0
    low: float = 0.0
    high: float = 0.0
    mean: float = 0.0
    std: float = 0.0
    clamp: bool = True
    clamp_low: float = -1e9
    clamp_high: float = 1e9
    units: str = ""

    # ---- constructors -----------------------------------------------------
    @classmethod
    def const(cls, c: float, units: str = "", lo: float = -1e9, hi: float = 1e9):
        return cls(mode="constant", value=c, low=c, high=c, mean=c, std=0.0,
                   clamp_low=lo, clamp_high=hi, units=units)

    @classmethod
    def uniform(cls, a: float, b: float, units: str = "", lo: float = -1e9, hi: float = 1e9):
        a, b = min(a, b), max(a, b)
        return cls(mode="uniform", value=0.5 * (a + b), low=a, high=b,
                   mean=0.5 * (a + b), std=(b - a) / math.sqrt(12.0),
                   clamp_low=lo, clamp_high=hi, units=units)

    @classmethod
    def normal(cls, m: float, s: float, units: str = "", lo: float = -1e9, hi: float = 1e9):
        return cls(mode="normal", value=m, low=m - 2 * s, high=m + 2 * s, mean=m,
                   std=abs(s), clamp_low=lo, clamp_high=hi, units=units)

    # ---- sampling ---------------------------------------------------------
    def sample(self, rng: np.random.Generator) -> float:
        if self.mode == "uniform":
            lo, hi = min(self.low, self.high), max(self.low, self.high)
            x = float(rng.uniform(lo, hi)) if hi > lo else float(lo)
        elif self.mode == "normal":
            x = float(rng.normal(self.mean, max(self.std, 0.0)))
        else:
            x = float(self.value)
        return self._clip(x)

    def nominal(self) -> float:
        if self.mode == "uniform":
            return self._clip(0.5 * (self.low + self.high))
        if self.mode == "normal":
            return self._clip(self.mean)
        return self._clip(self.value)

    def draw(self, rng: np.random.Generator, ideal: bool = False) -> float:
        """Sample, or return the nominal value when ``ideal`` physics is requested."""
        return self.nominal() if ideal else self.sample(rng)

    def is_random(self) -> bool:
        if self.mode == "uniform":
            return self.high > self.low
        if self.mode == "normal":
            return self.std > 0.0
        return False

    def _clip(self, x: float) -> float:
        if self.clamp:
            return float(min(max(x, self.clamp_low), self.clamp_high))
        return float(x)

    def describe(self) -> str:
        u = f" {self.units}" if self.units else ""
        if self.mode == "uniform":
            return f"U({self.low:g}, {self.high:g}){u}"
        if self.mode == "normal":
            return f"N({self.mean:g}, {self.std:g}){u}"
        return f"{self.value:g}{u}"


DP = DistributionParameter  # short alias used throughout the configs


def _c(v, units="", lo=-1e9, hi=1e9):
    return field(default_factory=lambda: DP.const(v, units, lo, hi))


def _u(a, b, units="", lo=-1e9, hi=1e9):
    return field(default_factory=lambda: DP.uniform(a, b, units, lo, hi))


def _n(m, s, units="", lo=-1e9, hi=1e9):
    return field(default_factory=lambda: DP.normal(m, s, units, lo, hi))


# ============================================================================
# 2. Configuration dataclasses
# ============================================================================
ROLLER_MAX_TIMESTEP_S = 0.0005               # stability limit of the contact-roller omniwheel model (R >= 0.18 m)


def roller_timestep(dt: float, ball_radius_m: float) -> float:
    """Largest stable step for the contact-roller model: 0.5 ms, 0.25 ms for balls under 18 cm radius."""
    return min(dt, ROLLER_MAX_TIMESTEP_S if ball_radius_m >= 0.18 else 0.5 * ROLLER_MAX_TIMESTEP_S)


@dataclass
class RobotGeometryConfig:
    """Nominal (structural) robot geometry and actuator datasheet values."""

    ball_radius_m: float = 0.25             # 50 cm diameter ball
    ball_mesh_subdivisions: int = 3          # icosphere level (3 -> 642 verts)
    ball_inertia_factor: float = 0.62        # I = k*m*R^2 (0.4 solid, 0.667 thin shell)
    zenith_angle_deg: float = DEFAULT_ZENITH_DEG   # contact angle from top pole (31 -> 40)
    wheel_azimuths_deg: List[float] = field(default_factory=lambda: list(DEFAULT_WHEEL_AZIMUTHS_DEG))
    wheel_diameter_m: float = DEFAULT_WHEEL_DIAMETER_M
    wheel_width_m: float = 0.024
    rollers_per_row: int = 6                 # multi-roller approximation (2 staggered rows)
    omniwheel_model: str = "virtual"         # "virtual" (Jacobian transmission) | "roller" (contact rollers)
    ball_mass_kg: float = 0.955              # weighed ball (constant: not randomised)
    head_mass_kg: float = 1.485              # total head incl. wheels, motors, electronics (constant: not randomised)
    head_radius_m: float = 0.15              # head dome radius (30 cm head, BB-8 proportions)
    head_dome_height_m: float = 0.0          # dome height above the collar (0 = auto: 0.66 x radius)
    head_collar_height_m: float = 0.0        # height of the cylindrical lower part (0 = auto: 0.24 x radius)
    head_clearance_m: float = 0.0            # extra gap between ball top / wheels and the head plate (visual + contact)
    head_inertia_kgm2: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])   # Ixx Iyy Izz about the
    # head CoM; all 0 = estimate from mass and size (measure with a bifilar pendulum for an accurate model)
    head_cog_height_m: float = 0.085         # CoG height above the top of the ball
    head_cog_offset_x_m: float = 0.0         # nominal head CoM offset along +X (forward) [m]
    head_cog_offset_y_m: float = 0.0         # nominal head CoM offset along +Y (left) [m]
    imu_height_m: float = 0.06               # IMU site height above top of the ball
    # wheel encoders (AS5600): "i2c" = one I2C bus per encoder (fixed address 0x36, no multiplexer) |
    # "analog" = the AS5600 OUT pin through an SPI ADC (MCP3208 12 bit / MCP3008 10 bit; the Jetson has no ADC)
    encoder_interface: str = "i2c"
    encoder_adc_bits: int = 12               # analog: ADC resolution (sets the angle step and speed noise)
    # how fast a wheel speed command may change [rad/s^2] (0 = no limit). Applied the same way in the simulator
    # and on the Jetson; the policy sees the limited command as its previous command.
    max_wheel_accel_rads2: float = 0.0
    encoder_adc_noise_lsb: float = 1.0       # analog: noise of the analog path in ADC counts (1 sigma)
    stepper_holding_torque_nm: float = STEPPER_HOLDING_TORQUE_NM
    stepper_rotor_inertia: float = STEPPER_ROTOR_INERTIA_KGM2
    stepper_full_steps_per_rev: int = STEPPER_FULL_STEPS_PER_REV
    tmc2208_microsteps: int = 16
    stepper_kv: float = 0.6                  # velocity-servo stiffness [N*m/(rad/s)] emulating a stiff stepper
    stepper_corner_speed_rads: float = 15.0  # pull-out torque starts dropping above this speed
    stepper_max_speed_rads: float = 45.0     # command saturation (~430 rpm)
    stepper_torque_at_max_frac: float = 0.35 # remaining torque fraction at max speed
    physics_timestep_s: float = 0.002        # 500 Hz physics
    control_hz: float = 100.0                # Jetson control loop rate

    @property
    def wheel_radius_m(self) -> float:
        return 0.5 * self.wheel_diameter_m

    @property
    def head_cog_offset_radius_m(self) -> float:
        return math.hypot(self.head_cog_offset_x_m, self.head_cog_offset_y_m)

    def head_cog_equilibrium_tilt_rad(self) -> tuple:
        """Static equilibrium (pitch_eq, roll_eq) [rad] so the offset head CoM sits above the ball centre."""
        l = max(self.ball_radius_m + self.head_cog_height_m, 1e-4)
        pitch_eq = -math.atan2(self.head_cog_offset_x_m, l)
        roll_eq = math.atan2(self.head_cog_offset_y_m, l)
        return pitch_eq, roll_eq

    @property
    def sim_timestep_s(self) -> float:
        """Timestep actually simulated. The contact-roller model needs <= 0.5 ms: its 2 g rollers (under 1 g of
        effective mass at the contact) and stiff roller/ball contacts go unstable at 2 ms - the head chatters
        and falls within a second."""
        if self.omniwheel_model == "roller":
            return roller_timestep(self.physics_timestep_s, self.ball_radius_m)
        return self.physics_timestep_s

    @property
    def frame_skip(self) -> int:
        return max(1, int(round(1.0 / (self.control_hz * self.sim_timestep_s))))

    @property
    def steps_per_rad(self) -> float:
        return self.stepper_full_steps_per_rev * self.tmc2208_microsteps / (2.0 * math.pi)


@dataclass
class BallRandomization:
    sliding_grip: DP = _u(0.7, 1.1, "mu", 0.05, 3)
    torsional_friction: DP = _u(0.002, 0.01, "m", 0.0, 0.1)
    rolling_resistance: DP = _u(0.0005, 0.004, "m", 0.0, 0.05)
    non_sphericity: DP = _c(0.0, "frac", 0.0, 0.1)    # ellipsoidal stretch fraction of R
    dent_depth_m: DP = _c(0.0, "m", 0.0, 0.02)        # max radial dent/bump depth
    dent_count: int = 12
    dent_width_rad: float = 0.25
    com_offset_m: DP = _c(0.0, "m", 0.0, 0.03)        # magnitude, random direction


@dataclass
class WheelRandomization:
    longitudinal_grip: DP = _u(0.7, 1.1, "mu", 0.05, 3)
    lateral_roller_resistance: DP = _u(0.0005, 0.003, "Nms/rad", 0.0, 0.1)
    rolling_resistance: DP = _u(0.0, 0.002, "Nms/rad", 0.0, 0.1)
    diameter_offset_frac: List[DP] = field(default_factory=lambda: [DP.const(0.0, "frac", -0.2, 0.2) for _ in range(3)])
    grip_offset_frac: List[DP] = field(default_factory=lambda: [DP.const(0.0, "frac", -0.8, 0.8) for _ in range(3)])


@dataclass
class HeadRandomization:
    cog_dx_m: DP = _n(0.0, 0.004, "m", -0.05, 0.05)
    cog_dy_m: DP = _n(0.0, 0.004, "m", -0.05, 0.05)
    cog_dz_m: DP = _n(0.0, 0.006, "m", -0.08, 0.08)


@dataclass
class ActuatorRandomization:
    voltage_torque_scale: DP = _u(0.85, 1.0, "x", 0.1, 1.5)   # supply sag -> torque scale
    deadband_rads: DP = _u(0.0, 0.08, "rad/s", 0.0, 2.0)       # stepper low-speed deadband
    latency_steps: DP = _c(1.0, "ctrl steps", 0, 10)           # command latency (rounded)
    kv_scale: DP = _u(0.8, 1.2, "x", 0.1, 5)                   # servo stiffness variation
    loop_jitter_prob: DP = _c(0.0, "prob", 0, 0.5)             # chance a control period is 1 physics step long/short


@dataclass
class IMURandomization:
    orient_noise_std_rad: DP = _u(0.002, 0.006, "rad", 0, 0.2)
    orient_drift_std_rad: DP = _u(0.0, 0.0005, "rad/sqrt(s)", 0, 0.05)
    yaw_drift_std_rad: DP = _u(0.0, 0.003, "rad/sqrt(s)", 0, 0.2)
    gyro_noise_std_rads: DP = _u(0.005, 0.02, "rad/s", 0, 1)
    gyro_drift_std_rads: DP = _u(0.0, 0.002, "rad/s/sqrt(s)", 0, 0.2)
    accel_noise_std_ms2: DP = _u(0.02, 0.12, "m/s^2", 0, 3)
    accel_drift_std_ms2: DP = _u(0.0, 0.01, "m/s^2/sqrt(s)", 0, 1)
    encoder_noise_std_rads: DP = _u(0.0, 0.05, "rad/s", 0, 2)
    mount_tilt_deg: DP = _c(0.0, "deg", 0, 10)        # IMU board not perfectly level: constant tilt bias
    dropout_prob: DP = _c(0.0, "prob", 0, 0.5)        # chance per step that IMU/encoder data is stale (I2C hiccup)


@dataclass
class DomainRandomizationConfig:
    ball: BallRandomization = field(default_factory=BallRandomization)
    wheels: WheelRandomization = field(default_factory=WheelRandomization)
    head: HeadRandomization = field(default_factory=HeadRandomization)
    actuators: ActuatorRandomization = field(default_factory=ActuatorRandomization)
    imu: IMURandomization = field(default_factory=IMURandomization)


@dataclass
class TerrainConfig:
    map_name: str = "flat"                  # "flat" | "obstacle_arena"
    off_ideal_nominal: bool = False         # [ ] Off (Ideal Nominal Physics)
    variable_grip: bool = False             # [ ] Variable Ground Texture / Grip
    rough_heightfield: bool = False         # [ ] Procedural Rough Ground (Heightfield)
    walls: bool = False                     # [ ] Walls / Arena Boundaries
    ramps: bool = False                     # [ ] Minor Ramps & Slopes
    bumps_stairs: bool = False              # [ ] Speed Bumps & Stairs
    arena_half_size_m: float = 3.0
    grip_tiles: int = 8
    tile_grip_factor: DP = _u(0.6, 1.25, "x", 0.05, 3)
    rough_amplitude_m: float = 0.012
    rough_resolution: int = 64
    ramp_slope_deg: float = 6.0
    bump_height_m: float = 0.012
    stair_step_m: float = 0.012
    ground_tilt_deg: DP = _c(0.0, "deg", 0.0, 20.0)   # random floor slope per episode (ground flatness)
    layout_seed: int = 7


@dataclass
class DisturbanceConfig:
    enabled: bool = False
    target_body: str = "head"               # "head" | "ball"
    interval_s: DP = _u(2.0, 5.0, "s", 0.05, 600)
    magnitude_n: DP = _u(2.0, 8.0, "N", 0.0, 500)
    azimuth_deg: DP = _u(0.0, 360.0, "deg")
    elevation_deg: DP = _c(0.0, "deg", -90, 90)
    duration_s: DP = _c(0.10, "s", 0.002, 5)


@dataclass
class RewardWeights:
    alive: float = 1.0
    upright: float = 1.0
    ang_vel: float = 0.02
    action: float = 0.01
    action_rate: float = 0.05
    drift: float = 0.5
    ball_velocity: float = 1.0              # penalise |v_ball| (linear: slow cruising is not free -> no drift)
    target_distance: float = 0.5
    target_progress: float = 5.0
    target_reached_bonus: float = 2.0
    fall_penalty: float = 50.0
    # progressive shaping: reward every degree the tilt gets closer to 0 (and the same penalty back when it
    # grows - potential based, so it cannot be farmed); a small penalty for hanging at the same non-zero tilt
    tilt_progress: float = 0.5              # per degree of tilt reduced (0 = off)
    stagnation: float = 0.05                # per control step stuck at the same tilt outside the dead zone (0 = off)
    stagnation_deadzone_deg: float = 2.0    # below this counts as upright (a randomised head CoM needs ~1-1.5 deg lean)
    # reward function: "standard" (the terms above) | "lagrange" (energy based, below)
    mode: str = "standard"
    # Lagrange reward: r = lagrange_v * V_n - lagrange_t * T_n - lagrange_drift * drift [per control step]
    #   V_n: potential energy of the head CoM above the ball centre, 1 = upright, 0 = at the fall angle
    #   T_n: kinetic energy of the whole robot / (m_head * g * l)   (the energy of tipping the head over)
    #   drift: distance from the start point [m] from wheel-encoder + gyro odometry (what the robot itself knows)
    lagrange_v: float = 1.0
    lagrange_t: float = 0.5
    lagrange_drift: float = 0.5
    lagrange_odometry_obs: bool = True      # the robot also READS that odometry (the home-direction inputs)


@dataclass
class EpisodeConfig:
    auto_reset_on_fall: bool = True
    fall_tilt_deg: float = 30.0
    detect_contact_loss: bool = True
    max_episode_s: float = 20.0
    spawn_x_m: float = 0.0                  # dedicated centre start point (0, 0)
    spawn_y_m: float = 0.0
    init_tilt_deg: DP = _u(0.0, 3.0, "deg", 0, 20)
    init_yaw_deg: DP = _c(0.0, "deg")
    target_enabled: bool = False
    hold_spawn_position: bool = True        # no waypoint -> target channels point back to the spawn point
                                            # (odometry start on the robot) so position hold is observable
    target_x_m: DP = _c(1.0, "m", -20, 20)
    target_y_m: DP = _c(0.0, "m", -20, 20)
    target_reach_radius_m: float = 0.10
    target_obs_clip_m: float = 2.0
    reward: RewardWeights = field(default_factory=RewardWeights)


@dataclass
class NetworkConfig:
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64])
    activation: str = "tanh"                # fixed by design (export/C++ use tanh)
    init: str = "orthogonal"                # "orthogonal" | "xavier"
    obs_mask: Dict[str, bool] = field(default_factory=lambda: {g.key: g.default_on for g in OBS_GROUPS})
    action_mask: List[bool] = field(default_factory=lambda: [True, True, True])
    action_mode: str = "velocity"           # "velocity" (step-rate) | "torque"
    # memory: the policy sees the last N readings (newest first) instead of only the current one, so it can
    # tell how this particular (randomised / uncertain) robot responds. 1 = off (only the current reading).
    obs_history: int = 1


@dataclass
class TrainingConfig:
    algorithm: str = "PPO"                  # "PPO" | "SAC"
    n_envs: int = 8
    vec_env: str = "subproc"                # "subproc" | "dummy"
    total_timesteps: int = 3_000_000
    learning_rate: float = 3e-4
    n_steps: int = 1024                     # PPO rollout per env
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.995
    gae_lambda: float = 0.95
    ent_coef: float = 0.0
    clip_range: float = 0.2
    log_std_init: float = -1.0
    sac_buffer_size: int = 500_000
    autosave_every_steps: int = 100_000
    autosave_every_minutes: float = 5.0
    best_window_episodes: int = 20
    eval_every_steps: int = 100_000           # deterministic evaluation on fixed seeds -> "best" model selection
    eval_episodes: int = 8
    eval_seconds: float = 40.0                # longer than training episodes: rewards long-horizon robustness
    # --- warm start: behaviour cloning of the classical controller, then RL fine-tuning ---
    warm_start: str = "bc_classical"          # "none" | "bc_classical"
    bc_samples: int = 150_000                 # teacher (state, action) pairs
    bc_epochs: int = 25
    bc_dagger_rounds: int = 2                 # student drives, classical teacher relabels (fixes compounding errors)
    bc_action_noise: float = 0.25             # executed-action noise while collecting (DART) -> recovery data
    bc_log_std: float = -2.3                  # PPO exploration std after warm start (exp(-2.3) ~ 0.1)
    value_warmup_epochs: int = 15             # fit the critic to teacher returns so PPO starts stable
    finetune_lr_scale: float = 0.3            # gentler PPO after a warm start (protects the cloned behaviour)
    finetune_clip_range: float = 0.1
    # --- automatic curriculum over the domain-randomisation strength ---
    curriculum: bool = True
    curriculum_start: float = 0.0             # 0 = nominal physics, 1 = full randomisation + pushes
    curriculum_step: float = 0.25
    curriculum_threshold: float = 0.85        # mean survival / max episode length needed to advance
    curriculum_window: int = 40               # episodes averaged for the decision
    # 'best' model = the better score on BOTH the exact robot and robots shifted by the parameter uncertainty
    # (only while uncertainty is active): a model that only works on your exact numbers is never kept
    select_on_worst: bool = True
    # classical controller: integral of the position error - removes the steady drift on slopes and with an
    # offset head CoM (measured: 5 deg slope 3.4 m -> 0.2 m drift in 20 s). 0 = off. The warm-start teacher stays
    # memoryless on purpose (so the network can copy it exactly); this applies to the classical controller itself.
    classical_integral: float = 4.0
    seed: int = 0
    device: str = "cpu"


@dataclass
class ResourceConfig:
    cpu_percent: int = 75                   # 25 / 50 / 75 / 100
    ram_ceiling_percent: float = 85.0       # system RAM usage that triggers checkpoint
    pause_on_ram_ceiling: bool = False


@dataclass
class ViewerConfig:
    mode: str = "single"                    # "single" | "grid" | "headless"
    grid_count: int = 8
    theme: str = "dark"
    width: int = 960
    height: int = 640
    record_seconds: float = 60.0


@dataclass
class CustomModelBinding:
    path: str = ""
    import_mode: str = "standalone"         # "standalone" | "head_shell" (STL/OBJ on parametric robot)
    mesh_scale: float = 1.0                 # 0.001 for CAD meshes in millimetres
    imu_body: str = ""
    ball_body: str = ""
    wheel_joints: List[str] = field(default_factory=lambda: ["", "", ""])


@dataclass
class StepperBenchConfig:
    """Bare stepper + encoder bench (one motor, output shaft with an optional load)."""
    load: str = "omniwheel"                 # "none" | "omniwheel" | "disc"
    omniwheel_mass_g: float = 45.0          # 58 mm omniwheel incl. hub (weigh yours)
    disc_mass_g: float = 100.0
    disc_diameter_mm: float = 60.0
    microsteps: int = 16                    # TMC2208 standalone: MS1=MS2=HIGH -> 1/16
    damping_ratio: float = 0.15             # rotor oscillation damping (driver + back-EMF)
    coulomb_friction_nm: float = 0.004      # bearing / seal friction
    detent_torque_nm: float = 0.015         # cogging torque of the unpowered motor
    latency_s: float = 0.0                  # command -> step output delay
    encoder_bits: int = 12                  # AS5600 = 12 bit
    encoder_noise_lsb: float = 0.7
    encoder_interface: str = "i2c"          # "i2c" (AS5600 registers, 12 bit) | "analog" (OUT pin -> SPI ADC)
    encoder_adc_bits: int = 12              # analog: MCP3208 = 12, MCP3008 = 10
    encoder_lpf_alpha: float = 0.5          # same velocity estimator as the Jetson runner
    control_hz: float = 100.0
    profile: str = "staircase"              # step | staircase | ramp | sine | move
    amplitude_rads: float = 20.0
    duration_s: float = 6.0
    frequency_hz: float = 1.0
    revolutions: float = 5.0
    serial_port: str = ""
    baud: int = 115200
    mount: str = "bracket"                  # 3D view: "bracket" (lying) | "on_back" (shaft up) | "free"
    rotate_x_deg: float = 0.0               # extra rotation of the whole bench model (world axes)
    rotate_y_deg: float = 0.0
    rotate_z_deg: float = 0.0


# randomisation groups that can be ramped in one after another (key, label)
RAMP_GROUPS = [("imu", "IMU noise / drift / mounting"), ("actuators", "Motors: voltage, latency, deadband"),
               ("ball", "Ball: grip, friction, shape"), ("wheels", "Omniwheels: grip, wear"),
               ("head", "Head: CoM offset"), ("terrain", "Ground: slope, grip, roughness"),
               ("pushes", "Pushes")]


@dataclass
class GroupRamp:
    """When a randomisation group becomes active (in curriculum difficulty or training progress, 0..1)."""
    start: float = 0.0                      # below this the group stays at its nominal value
    full: float = 1.0                       # from here on the group uses `strength` of its configured range
    strength: float = 1.0                   # robustness share at full (1 = the whole range you set)


@dataclass
class RobustnessSchedule:
    """Ramp the randomisations in one after another instead of all at once (Randomization tab)."""
    staggered: bool = True                  # False = every group follows the difficulty together (old behaviour)
    ramp_by: str = "curriculum"             # "curriculum" (as the robot succeeds) | "progress" (training steps)
    imu: GroupRamp = field(default_factory=lambda: GroupRamp(0.0, 0.4))
    actuators: GroupRamp = field(default_factory=lambda: GroupRamp(0.1, 0.5))
    ball: GroupRamp = field(default_factory=lambda: GroupRamp(0.2, 0.6))
    wheels: GroupRamp = field(default_factory=lambda: GroupRamp(0.25, 0.65))
    head: GroupRamp = field(default_factory=lambda: GroupRamp(0.3, 0.7))
    terrain: GroupRamp = field(default_factory=lambda: GroupRamp(0.5, 0.9))
    pushes: GroupRamp = field(default_factory=lambda: GroupRamp(0.6, 1.0))


def group_level(sched: "RobustnessSchedule", group: str, difficulty: float) -> float:
    """How strongly a group is randomised (0 = nominal value, 1 = its full range) at this difficulty."""
    d = min(1.0, max(0.0, float(difficulty)))
    g = getattr(sched, group, None) if sched is not None else None
    if g is None or not sched.staggered:
        return d * (g.strength if g is not None else 1.0)
    if d <= g.start:
        return 0.0
    span = max(1e-6, g.full - g.start)
    return float(g.strength) * min(1.0, (d - g.start) / span)


def all_group_levels(sched: "RobustnessSchedule", difficulty: float) -> Dict[str, float]:
    return {k: group_level(sched, k, difficulty) for k, _ in RAMP_GROUPS}


@dataclass
class UncertaintyConfig:
    """'Uncertainty %': on a fraction of the episodes EVERY value you set (geometry, masses, CoM, motor data and the
    centres of all randomisation ranges) is shifted by a random +-percent. The robot then never trains on exactly
    the numbers you measured, so small measurement errors cannot break the policy. Costs training time: the
    network needs more steps to master the extra variation. Can be changed while training runs."""
    percent: float = 0.0                    # +- relative change of every value (0 = off)
    episode_fraction: float = 0.3           # share of episodes that get a perturbed robot ("every now and then")
    start_after_steps: int = 0              # only from this many training steps on (learn the basics first)
    include_geometry: bool = True           # also ball / wheel / zenith / head dimensions (rebuilds those episodes)
    # automatic ramp: after each evaluation raise the percent by auto_step while the robot survives >= auto_up_at of
    # the evaluation episode, lower it below auto_down_below (never above auto_max)
    auto: bool = False
    auto_max: float = 10.0
    auto_step: float = 1.0
    auto_up_at: float = 0.9
    auto_down_below: float = 0.5


@dataclass
class HeadBoardConfig:
    """Physical test 'head only': the BB-8 head on its three omniwheels on a flat board that tilts in roll and
    pitch (people tilt a table / board by hand). Model 'Head only on tilting board'. Requirements: Flat surface
    design plan (Olivier)."""
    task: str = "hold"                      # "hold" = stay at the start position (encoder odometry) | "climb" = uphill
    board_size_m: float = 2.0               # square board
    max_tilt_deg: float = 15.0              # roll and pitch range +- (the plan: 30; this head holds ~24 deg, tips
                                            # at ~28 deg; 15 per axis is up to 21 combined: under the grip limit)
    rate_sigma_degs: float = 15.0           # tilt rate ~ N(0, sigma), per axis   (the plan says rad/s: that would
    rate_clip_degs: float = 25.0            # clipped to +-this                    swing +-30 deg in 0.04 s -> deg/s)
    rate_change_s: float = 1.0              # new rates every this long, and whenever an axis reaches its limit
    episode_s: float = 20.0
    # 'hold' = go to a target and hold it there: the target starts this far from the head (random direction) and
    # moves target_moves times per episode (0 / 0 = the plan's "stay at the start position")
    target_min_m: float = 0.10
    target_max_m: float = 0.50
    target_moves: int = 1
    cmd_deadband: float = 0.03              # |action| below this -> 0 (a network never outputs exactly 0: no creep)
    still_weight: float = 2.0               # within overshoot_radius of the target: - this x mean |wheel command|
    climb_slope_hold_s: float = 6.0         # 'climb': the board moves to a slope and holds it this long (uphill is
                                            # findable), pointing back to the centre when the head is far out
    curriculum_start_frac: float = 0.3      # training starts with this share of max tilt / tilt speed and grows to
                                            # all of it as the head succeeds (curriculum off: all of it at once)
    wheel_grip: float = 0.9                 # omniwheel roller grip on the board (friction coefficient)
    max_wheel_speed_rads: float = 12.0      # |action| = 1 -> this wheel speed (12 rad/s ~ 0.35 m/s at the rim; the
                                            # plan's speeds are 0.05-0.15 m/s; the robot's 45 rad/s made PPO's
                                            # exploration throw the head around the board)
    # climb reward: + for climbing, - for going down; halved below slow_speed; exponential penalty above fast_speed
    climb_weight: float = 20.0              # per m/s of height gained by driving (not by the board tilting)
    slow_speed_ms: float = 0.05
    fast_speed_ms: float = 0.15
    fast_penalty: float = 0.05              # x (exp(growth * (v - fast) / 0.01) - 1), at most fall_penalty a step
    fast_growth: float = 0.5                # per 0.01 m/s above fast_speed
    # hold reward: closeness first; slight penalty for overshooting the start; exponential penalty with distance
    hold_weight: float = 1.0                # x exp(-d / hold_scale)
    hold_scale_m: float = 0.10
    progress_weight: float = 20.0           # per metre the distance shrinks (potential difference: no farming)
    overshoot_weight: float = 0.5           # per m/s moving away from the start while within overshoot_radius
    overshoot_radius_m: float = 0.05
    far_penalty: float = 0.2                # x (exp(d / far_scale) - 1)
    far_scale_m: float = 0.25
    fall_penalty: float = 50.0              # tipped over or off the board


@dataclass
class BenchRLConfig:
    """Reinforcement-learning task on the stepper bench (model 'Stepper Bench' -> Start training)."""
    task: str = "position"                  # "position": turn the shaft to target angles | "speed": track speeds
    episode_s: float = 8.0
    max_cmd_rads: float = 60.0              # speed command limit (and |a| = 1 in "absolute" mode)
    action: str = "delta"                   # "delta": a = change of the speed command per tick | "absolute"
    max_step_rads: float = 40.0             # "delta": |a| = 1 changes the command by this much per 10 ms tick
    target_turns: float = 3.0               # position targets within +- this many turns of the start
    speed_ref_max_rads: float = 55.0        # speed task: references up to this (steps > ~30 rad/s stall)
    hold_min_s: float = 1.5                 # a new target / reference every hold_min..hold_max seconds
    hold_max_s: float = 3.0
    # domain randomisation at difficulty 1 (difficulty 0 = the bench settings as configured)
    load_scale_min: float = 0.7             # x inertia of what is on the shaft
    load_scale_max: float = 6.0
    voltage_scale_min: float = 0.65         # supply / current headroom -> torque
    voltage_scale_max: float = 1.05
    friction_max_nm: float = 0.012
    latency_max_s: float = 0.03
    encoder_noise_max_lsb: float = 1.5
    # reward
    w_smooth: float = 0.05                  # penalty on command changes (normalised units)
    stall_penalty: float = 80.0             # lost synchronisation ends the episode (must outweigh speed)


@dataclass
class PluginConfig:
    directory: str = "plugins"              # relative to the app folder (next to the .exe when packaged)
    enabled: List[str] = field(default_factory=list)            # plugin file names, e.g. "wind_gusts.py"
    settings: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # plugin -> setting -> value
    reward_weights: Dict[str, float] = field(default_factory=dict)      # reward term -> weight override


@dataclass
class AppConfig:
    schema_version: int = CONFIG_SCHEMA_VERSION
    model_type: str = "bb8"                 # "bb8" | "validation_rig" | "stepper_bench" | "head_board" | "custom"
    robot: RobotGeometryConfig = field(default_factory=RobotGeometryConfig)
    randomization: DomainRandomizationConfig = field(default_factory=DomainRandomizationConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    resources: ResourceConfig = field(default_factory=ResourceConfig)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    custom: CustomModelBinding = field(default_factory=CustomModelBinding)
    plugins: PluginConfig = field(default_factory=PluginConfig)
    bench: StepperBenchConfig = field(default_factory=StepperBenchConfig)
    bench_rl: BenchRLConfig = field(default_factory=BenchRLConfig)
    head_board: HeadBoardConfig = field(default_factory=HeadBoardConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    robustness: RobustnessSchedule = field(default_factory=RobustnessSchedule)
    workspace_dir: str = "workspace"

    # convenience ----------------------------------------------------------
    def copy(self) -> "AppConfig":
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AppConfig":
        cfg = _from_dict(cls, migrate_config_dict(d))
        cfg.schema_version = CONFIG_SCHEMA_VERSION
        return cfg

    @classmethod
    def from_json(cls, s: str) -> "AppConfig":
        return cls.from_dict(json.loads(s))

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path

    @classmethod
    def load(cls, path: str) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())


def _migrate_v1_to_v2(d: Dict[str, Any]) -> Dict[str, Any]:
    """v1 (before Dec 2026): no field changed meaning; new fields (reward shaping, randomisation ramps,
    observation history, ...) take their defaults. Kept as the template for real migrations."""
    return d


def _migrate_v2_to_v3(d: Dict[str, Any]) -> Dict[str, Any]:
    """v3: ball and head mass are robot constants, no longer randomisation ranges. A ball mass the user had set
    as a constant is kept; a range (the old estimate 2-3 kg) is dropped for the measured default. The head mass
    in the robot section was already the value the model was built from."""
    d = copy.deepcopy(d)
    rnd = d.get("randomization") or {}
    ball = (rnd.get("ball") or {}).pop("mass_kg", None)
    (rnd.get("head") or {}).pop("mass_kg", None)
    if isinstance(ball, dict) and ball.get("mode") == "constant" and "value" in ball:
        d.setdefault("robot", {})["ball_mass_kg"] = float(ball["value"])
    return d


# version -> function that turns a dict of that version into the next version
CONFIG_MIGRATIONS = {1: _migrate_v1_to_v2, 2: _migrate_v2_to_v3}


def migrate_config_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Bring a saved configuration dict (project, session, preset, wizard) up to CONFIG_SCHEMA_VERSION.
    Files from a newer app version load forgivingly (unknown fields are ignored)."""
    if not isinstance(d, dict):
        return d
    d = dict(d)
    v = int(d.get("schema_version", 1) or 1)
    while v < CONFIG_SCHEMA_VERSION and v in CONFIG_MIGRATIONS:
        d = CONFIG_MIGRATIONS[v](d)
        v += 1
    d["schema_version"] = max(v, int(d.get("schema_version", 1) or 1))
    return d


def _from_dict(cls, d):
    """Recursive, forgiving dataclass reconstruction (unknown keys ignored,
    missing keys keep their defaults -> old session files stay loadable)."""
    if not dataclasses.is_dataclass(cls) or not isinstance(d, dict):
        return d
    hints = typing.get_type_hints(cls)
    obj = cls()
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        val = d[f.name]
        tp = hints.get(f.name, f.type)
        origin = typing.get_origin(tp)
        args = typing.get_args(tp)
        if dataclasses.is_dataclass(tp):
            val = _from_dict(tp, val)
        elif origin in (list, List) and args and dataclasses.is_dataclass(args[0]):
            val = [_from_dict(args[0], v) for v in val]
        elif origin in (dict, Dict) and isinstance(val, dict):
            merged = dict(getattr(obj, f.name))
            merged.update(val)
            val = merged
        setattr(obj, f.name, val)
    return obj


def default_config() -> AppConfig:
    return AppConfig()


# ============================================================================
# 3. Observation / action channel specification (single source of truth)
# ============================================================================
@dataclass(frozen=True)
class ObsGroup:
    key: str
    label: str
    channels: tuple            # channel names (also C++ argument names)
    scale: tuple               # raw -> normalised multiplier
    units: str
    default_on: bool = True


OBS_GROUPS: List[ObsGroup] = [
    ObsGroup("imu_rpy", "IMU Roll / Pitch / Yaw", ("imu_roll_rad", "imu_pitch_rad", "imu_yaw_rad"),
             (1 / 0.3, 1 / 0.3, 1 / math.pi), "rad"),
    ObsGroup("imu_gyro", "IMU Angular Velocities", ("imu_gx_rads", "imu_gy_rads", "imu_gz_rads"),
             (1 / 2.0, 1 / 2.0, 1 / 2.0), "rad/s"),
    ObsGroup("imu_accel", "IMU Linear Accelerations", ("imu_ax_ms2", "imu_ay_ms2", "imu_az_ms2"),
             (1 / GRAVITY, 1 / GRAVITY, 1 / GRAVITY), "m/s^2"),
    ObsGroup("enc_vel", "3x Magnetic Encoder Velocities", ("enc1_vel_rads", "enc2_vel_rads", "enc3_vel_rads"),
             (1 / 20.0, 1 / 20.0, 1 / 20.0), "rad/s"),
    ObsGroup("enc_pos", "3x Encoder Positions (sin/cos-free, wrapped)", ("enc1_pos_rad", "enc2_pos_rad", "enc3_pos_rad"),
             (1 / math.pi, 1 / math.pi, 1 / math.pi), "rad", False),
    ObsGroup("target_err", "Target (dx, dy) Error [heading frame]", ("target_dx_m", "target_dy_m"),
             (1 / 1.0, 1 / 1.0), "m"),
    ObsGroup("prev_cmd", "Previous Motor Commands", ("prev_motor1_cmd", "prev_motor2_cmd", "prev_motor3_cmd"),
             (1.0, 1.0, 1.0), "norm [-1,1]"),
]
OBS_GROUP_BY_KEY = {g.key: g for g in OBS_GROUPS}
ALL_OBS_CHANNELS: List[str] = [c for g in OBS_GROUPS for c in g.channels]
ALL_OBS_SCALES: List[float] = [s for g in OBS_GROUPS for s in g.scale]

ACTION_CHANNELS = ("motor1", "motor2", "motor3")


def active_obs_indices(obs_mask: Dict[str, bool]) -> List[int]:
    """Indices into the *full* observation vector that are fed to the network."""
    idx, k = [], 0
    for g in OBS_GROUPS:
        n = len(g.channels)
        if obs_mask.get(g.key, g.default_on):
            idx.extend(range(k, k + n))
        k += n
    return idx


def active_obs_names(obs_mask: Dict[str, bool]) -> List[str]:
    return [ALL_OBS_CHANNELS[i] for i in active_obs_indices(obs_mask)]


def active_action_indices(action_mask: Sequence[bool]) -> List[int]:
    return [i for i, on in enumerate(action_mask) if on]


# ============================================================================
# 4. Presets & helpers
# ============================================================================
def iter_distribution_params(cfg: AppConfig):
    """Yield (dotted_path, DistributionParameter) for every DP in the config."""
    def walk(obj, prefix):
        if isinstance(obj, DistributionParameter):
            yield prefix, obj
        elif dataclasses.is_dataclass(obj):
            for f in dataclasses.fields(obj):
                yield from walk(getattr(obj, f.name), f"{prefix}.{f.name}" if prefix else f.name)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from walk(v, f"{prefix}[{i}]")
    yield from walk(cfg, "")


def apply_ideal_preset(cfg: AppConfig) -> AppConfig:
    """Return a copy where every DistributionParameter is collapsed to its nominal."""
    out = cfg.copy()
    for _, dp in iter_distribution_params(out):
        v = dp.nominal()
        dp.mode, dp.value = "constant", v
    out.terrain.off_ideal_nominal = True
    out.terrain.rough_heightfield = False
    out.terrain.variable_grip = False
    out.terrain.ramps = False
    out.terrain.bumps_stairs = False
    out.terrain.ground_tilt_deg = DP.const(0.0, "deg", 0.0, 20.0)
    out.disturbance.enabled = False
    return out


# ----------------------------------------------------------------------------- parameter uncertainty
# Robot values that change the generated model (the episode gets a rebuilt MuJoCo model).
UNCERTAIN_GEOMETRY_REL = ("ball_radius_m", "wheel_diameter_m", "wheel_width_m", "zenith_angle_deg",
                          "head_radius_m", "head_cog_height_m", "imu_height_m", "ball_inertia_factor")
# Values with no natural scale (centred on 0): shifted by +-percent of this length / angle instead.
UNCERTAIN_GEOMETRY_ABS = {"head_cog_offset_x_m": 0.15, "head_cog_offset_y_m": 0.15}
UNCERTAIN_AZIMUTH_SCALE_DEG = 20.0          # +-5 % -> wheel mounting angle error +-1 deg
# Masses: set on the model at every reset (no rebuild), shifted on every uncertain episode.
UNCERTAIN_MASS_REL = ("ball_mass_kg", "head_mass_kg")
# Robot values used by the motor model every step (no rebuild).
UNCERTAIN_MOTOR_REL = ("stepper_holding_torque_nm", "stepper_rotor_inertia", "stepper_kv",
                       "stepper_corner_speed_rads", "stepper_torque_at_max_frac")


def _scale_dp(dp: DistributionParameter, f: float) -> DistributionParameter:
    """Shift a distribution's whole range by the factor f (its shape stays the same)."""
    out = copy.deepcopy(dp)
    out.value, out.low, out.high, out.mean, out.std = dp.value * f, dp.low * f, dp.high * f, dp.mean * f, dp.std * abs(f)
    if dp.clamp:
        lo, hi = min(dp.clamp_low, dp.clamp_high), max(dp.clamp_low, dp.clamp_high)
        out.value, out.low, out.high, out.mean = (min(max(x, lo), hi) for x in (out.value, out.low, out.high, out.mean))
    return out


def perturb_config(cfg: AppConfig, percent: float, rng: np.random.Generator,
                   include_geometry: bool = True) -> AppConfig:
    """Copy of ``cfg`` with every physical value shifted by a random +-``percent`` (independently per value).

    Covered: robot geometry (optional), masses, head CoM, wheel mounting angles, motor data, and the centre of every
    domain-randomisation range and the push strength. Not touched: timing (physics step, control rate), episode
    rules, rewards, training settings, observation layout - so the policy interface stays identical."""
    if percent <= 0:
        return cfg
    u = percent / 100.0
    out = cfg.copy()
    rc = out.robot
    e = lambda: float(rng.uniform(-u, u))
    if include_geometry:
        for k in UNCERTAIN_GEOMETRY_REL:
            setattr(rc, k, getattr(rc, k) * (1.0 + e()))
        for k, scale in UNCERTAIN_GEOMETRY_ABS.items():
            setattr(rc, k, getattr(rc, k) + e() * scale)
        rc.wheel_azimuths_deg = [a + e() * UNCERTAIN_AZIMUTH_SCALE_DEG for a in rc.wheel_azimuths_deg]
    for k in UNCERTAIN_MASS_REL + UNCERTAIN_MOTOR_REL:
        setattr(rc, k, getattr(rc, k) * (1.0 + e()))
    rc.stepper_torque_at_max_frac = min(1.0, rc.stepper_torque_at_max_frac)

    def walk(obj):
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            if isinstance(v, DistributionParameter):
                setattr(obj, f.name, _scale_dp(v, 1.0 + e()))
            elif isinstance(v, list) and v and isinstance(v[0], DistributionParameter):
                setattr(obj, f.name, [_scale_dp(x, 1.0 + e()) for x in v])
            elif dataclasses.is_dataclass(v):
                walk(v)
    walk(out.randomization)
    out.disturbance.magnitude_n = _scale_dp(out.disturbance.magnitude_n, 1.0 + e())
    return out


def geometry_key(rc: "RobotGeometryConfig") -> tuple:
    """Everything in the robot config that changes the generated model."""
    vals = [getattr(rc, k) for k in UNCERTAIN_GEOMETRY_REL] + [getattr(rc, k) for k in UNCERTAIN_GEOMETRY_ABS]
    vals += list(rc.wheel_azimuths_deg) + [rc.head_dome_height_m, rc.head_collar_height_m, rc.head_clearance_m]
    vals += list(rc.head_inertia_kgm2)
    return tuple(round(float(v), 7) for v in vals)


ROBUSTNESS_PRESETS = ("ideal", "mild", "real_world", "aggressive")


def apply_robustness_preset(cfg: AppConfig, preset: str) -> AppConfig:
    """Return a copy of ``cfg`` configured for a named robustness tier.

    Preserves structural robot geometry (including nominal head CoM offset) and
    adjusts domain randomisation, ground flatness, head CoM uncertainty, and pushes.
    """
    p = preset.lower().strip()
    if p == "ideal":
        return apply_ideal_preset(cfg)
    out = cfg.copy()
    r = out.randomization
    t = out.terrain
    d = out.disturbance
    t.off_ideal_nominal = False
    if p == "mild":
        r.ball.sliding_grip = DP.uniform(0.8, 1.05, "mu", 0.05, 3)
        r.ball.non_sphericity = DP.const(0.0, "frac", 0.0, 0.1)
        r.ball.dent_depth_m = DP.const(0.0, "m", 0.0, 0.02)
        r.ball.com_offset_m = DP.uniform(0.0, 0.003, "m", 0.0, 0.03)
        r.head.cog_dx_m = DP.normal(0.0, 0.004, "m", -0.05, 0.05)
        r.head.cog_dy_m = DP.normal(0.0, 0.004, "m", -0.05, 0.05)
        r.head.cog_dz_m = DP.normal(0.0, 0.005, "m", -0.08, 0.08)
        r.actuators.voltage_torque_scale = DP.uniform(0.90, 1.0, "x", 0.1, 1.5)
        r.actuators.deadband_rads = DP.uniform(0.0, 0.05, "rad/s", 0.0, 2.0)
        r.actuators.latency_steps = DP.const(1.0, "ctrl steps", 0, 10)
        r.imu.mount_tilt_deg = DP.uniform(0.0, 0.5, "deg", 0, 10)
        t.ground_tilt_deg = DP.uniform(0.0, 2.0, "deg", 0.0, 20.0)
        t.rough_heightfield = False
        t.variable_grip = False
        d.enabled = False
    elif p == "real_world":
        r.ball.sliding_grip = DP.uniform(0.65, 1.15, "mu", 0.05, 3)
        r.ball.non_sphericity = DP.uniform(0.0, 0.008, "frac", 0.0, 0.1)
        r.ball.dent_depth_m = DP.uniform(0.0, 0.002, "m", 0.0, 0.02)
        r.ball.com_offset_m = DP.uniform(0.0, 0.008, "m", 0.0, 0.03)
        r.head.cog_dx_m = DP.normal(0.0, 0.010, "m", -0.05, 0.05)
        r.head.cog_dy_m = DP.normal(0.0, 0.010, "m", -0.05, 0.05)
        r.head.cog_dz_m = DP.normal(0.0, 0.010, "m", -0.08, 0.08)
        r.actuators.voltage_torque_scale = DP.uniform(0.80, 1.05, "x", 0.1, 1.5)
        r.actuators.deadband_rads = DP.uniform(0.0, 0.10, "rad/s", 0.0, 2.0)
        r.actuators.latency_steps = DP.uniform(0.0, 2.0, "ctrl steps", 0, 10)
        r.imu.orient_noise_std_rad = DP.uniform(0.002, 0.008, "rad", 0, 0.2)
        r.imu.gyro_noise_std_rads = DP.uniform(0.005, 0.025, "rad/s", 0, 1)
        r.imu.mount_tilt_deg = DP.uniform(0.0, 1.0, "deg", 0, 10)
        r.imu.dropout_prob = DP.uniform(0.0, 0.02, "prob", 0, 0.5)
        r.actuators.loop_jitter_prob = DP.uniform(0.0, 0.1, "prob", 0, 0.5)
        t.ground_tilt_deg = DP.uniform(0.0, 4.0, "deg", 0.0, 20.0)
        t.rough_heightfield = True
        t.rough_amplitude_m = 0.008
        t.variable_grip = True
        d.enabled = True
        d.magnitude_n = DP.uniform(1.5, 5.0, "N", 0.0, 500)
        d.interval_s = DP.uniform(3.0, 6.0, "s", 0.05, 600)
    elif p == "aggressive":
        r.ball.sliding_grip = DP.uniform(0.50, 1.25, "mu", 0.05, 3)
        r.ball.non_sphericity = DP.uniform(0.0, 0.015, "frac", 0.0, 0.1)
        r.ball.dent_depth_m = DP.uniform(0.0, 0.004, "m", 0.0, 0.02)
        r.ball.com_offset_m = DP.uniform(0.0, 0.015, "m", 0.0, 0.03)
        r.head.cog_dx_m = DP.normal(0.0, 0.018, "m", -0.05, 0.05)
        r.head.cog_dy_m = DP.normal(0.0, 0.018, "m", -0.05, 0.05)
        r.head.cog_dz_m = DP.normal(0.0, 0.015, "m", -0.08, 0.08)
        r.actuators.voltage_torque_scale = DP.uniform(0.72, 1.08, "x", 0.1, 1.5)
        r.actuators.deadband_rads = DP.uniform(0.0, 0.16, "rad/s", 0.0, 2.0)
        r.actuators.latency_steps = DP.uniform(0.0, 3.0, "ctrl steps", 0, 10)
        r.imu.orient_noise_std_rad = DP.uniform(0.004, 0.014, "rad", 0, 0.2)
        r.imu.gyro_noise_std_rads = DP.uniform(0.01, 0.04, "rad/s", 0, 1)
        r.imu.mount_tilt_deg = DP.uniform(0.0, 2.0, "deg", 0, 10)
        r.imu.dropout_prob = DP.uniform(0.0, 0.05, "prob", 0, 0.5)
        r.actuators.loop_jitter_prob = DP.uniform(0.0, 0.2, "prob", 0, 0.5)
        t.ground_tilt_deg = DP.uniform(0.0, 7.0, "deg", 0.0, 20.0)
        t.rough_heightfield = True
        t.rough_amplitude_m = 0.014
        t.variable_grip = True
        d.enabled = True
        d.magnitude_n = DP.uniform(3.0, 10.0, "N", 0.0, 500)
        d.interval_s = DP.uniform(2.0, 4.5, "s", 0.05, 600)
    return out


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def is_bench_task(cfg: AppConfig) -> bool:
    """Training / policies for the stepper bench instead of the BB-8 robot."""
    return cfg.model_type == "stepper_bench"


def is_head_board_task(cfg: AppConfig) -> bool:
    """Training / policies for the head-only test on a tilting board."""
    return cfg.model_type == "head_board"


def is_custom_task(cfg: AppConfig) -> bool:
    """A task with its own observation layout (not the BB-8 robot's OBS_GROUPS): bench or head on board."""
    return is_bench_task(cfg) or is_head_board_task(cfg)


def task_workspace(cfg: AppConfig) -> str:
    """Where a task's policies, checkpoints and sessions live (task results never overwrite the robot's)."""
    ws = os.path.abspath(cfg.workspace_dir)
    if is_bench_task(cfg):
        return os.path.join(ws, "stepper_bench_rl")
    if is_head_board_task(cfg):
        return os.path.join(ws, "head_board_rl")
    return ws


def ensure_workspace(cfg: AppConfig, task: bool = False) -> str:
    ws = task_workspace(cfg) if task else os.path.abspath(cfg.workspace_dir)
    for sub in ("", "checkpoints", "sessions", "exports", "telemetry", "wizard_sessions"):
        os.makedirs(os.path.join(ws, sub), exist_ok=True)
    return ws


def create_experiment_bundle(out_dir: str, cfg: AppConfig, files: Dict[str, Optional[str]],
                             extra_text: Optional[Dict[str, str]] = None) -> str:
    """Package an experiment into ``bb8_experiment_<timestamp>.zip``.

    ``files`` maps archive-name -> local path (missing/None paths are skipped and
    listed in MANIFEST.txt so the bundle documents what was unavailable).
    """
    os.makedirs(out_dir, exist_ok=True)
    stamp = timestamp()
    zpath = os.path.join(out_dir, f"bb8_experiment_{stamp}.zip")
    manifest = [f"{APP_NAME} v{APP_VERSION}", f"Created: {stamp}", ""]
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("config_snapshot.json", cfg.to_json())
        manifest.append("config_snapshot.json  (all domain-randomisation & hyper-parameters)")
        for arc, p in files.items():
            if p and os.path.isfile(p):
                z.write(p, arc)
                manifest.append(f"{arc}  <- {p}")
            else:
                manifest.append(f"{arc}  (not available at export time)")
        for arc, text in (extra_text or {}).items():
            z.writestr(arc, text)
            manifest.append(arc)
        z.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    return zpath


# ============================================================================
# 5. Themes (Qt stylesheets + PyQtGraph palette)
# ============================================================================
THEMES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg": "#111419", "panel": "#181d25", "panel2": "#202632", "hover": "#283040", "border": "#2e3748",
        "text": "#e2e7f0", "muted": "#8b97ab", "accent": "#ff8a1f", "accent2": "#35a7ff",
        "danger": "#e5484d", "ok": "#3ccf7e", "plot_bg": "#0e1116", "plot_fg": "#aab3c2",
        "warn": "#ffb300", "warn_bg": "#2e2408",
        # buttons: optional (raised grey), important (blue), disabled (flat)
        "btn_top": "#353f52", "btn_bot": "#2a3242", "btn_border": "#5a677f", "btn_hover": "#3d495f",
        "imp_top": "#235a8f", "imp_bot": "#1b4a77", "imp_border": "#5cb8ff", "imp_text": "#ffffff",
        "acc_bot": "#e8760f", "acc_border": "#ffb066", "acc_text": "#111419",
        "dis_bg": "#1a1f27", "dis_text": "#5c6779", "dis_border": "#2a313e",
    },
    "light": {
        "bg": "#f2f4f8", "panel": "#ffffff", "panel2": "#eaedf3", "hover": "#dfe5ef", "border": "#cbd2de",
        "text": "#1a2232", "muted": "#5a667a", "accent": "#d96800", "accent2": "#0b6bcb",
        "danger": "#c62828", "ok": "#1b8a4b", "plot_bg": "#ffffff", "plot_fg": "#333a46",
        "warn": "#a86400", "warn_bg": "#fff4d6",
        "btn_top": "#ffffff", "btn_bot": "#e9edf3", "btn_border": "#8f9bb0", "btn_hover": "#f4f8fe",
        "imp_top": "#e6f1fd", "imp_bot": "#d2e6fa", "imp_border": "#0b6bcb", "imp_text": "#08427f",
        "acc_bot": "#c25d00", "acc_border": "#9c4b00", "acc_text": "#ffffff",
        "dis_bg": "#eef0f4", "dis_text": "#a6aebb", "dis_border": "#d8dde5",
    },
}
PLOT_PENS = ["#ff8a1f", "#35a7ff", "#3ccf7e", "#e5484d", "#b07cff", "#f5d142", "#38d9d9", "#ff5fa2"]


def _qss_icon(name: str, svg: str) -> str:
    """Write a small SVG used by the stylesheet (Qt style sheets can only load images from files)."""
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "bb8_studio_qss")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".svg")
    try:
        if not os.path.isfile(p) or open(p).read() != svg:
            with open(p, "w") as f:
                f.write(svg)
    except OSError:
        return ""
    return p.replace("\\", "/")


def make_stylesheet(theme: str = "dark") -> str:
    t = THEMES.get(theme, THEMES["dark"])
    tick = _qss_icon("check_white", '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
                     '<path d="M3 7.4 5.8 10 11 4" fill="none" stroke="#ffffff" stroke-width="2" '
                     'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    tick_img = f'image: url("{tick}");' if tick else ""

    def chevron(direction: str, color: str) -> str:
        pts = {"up": "3,6.5 5,4 7,6.5", "down": "3,3.5 5,6 7,3.5",
               "left": "6.5,3 4,5 6.5,7", "right": "3.5,3 6,5 3.5,7"}[direction]
        p = _qss_icon(f"chev_{direction}_{color.strip('#')}",
                      '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                      f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" '
                      'stroke-linecap="round" stroke-linejoin="round"/></svg>')
        return f'image: url("{p}");' if p else ""
    return f"""
    QWidget {{ background-color: {t['bg']}; color: {t['text']}; font-size: 12px; }}
    QMainWindow::separator {{ background: {t['border']}; width: 2px; height: 2px; }}
    QMenuBar {{ background: {t['panel']}; border-bottom: 1px solid {t['border']}; padding: 2px 4px; }}
    QMenuBar::item {{ padding: 4px 8px; border-radius: 4px; }}
    QMenuBar::item:selected {{ background: {t['hover']}; }}
    QMenu {{ background: {t['panel']}; border: 1px solid {t['border']}; padding: 4px; }}
    QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {t['accent2']}; color: white; }}
    QDockWidget {{ titlebar-close-icon: none; }}
    QDockWidget::title {{ background: {t['panel2']}; padding: 6px 8px; font-weight: 600;
                          border-bottom: 1px solid {t['border']}; }}
    QToolBar {{ background: {t['panel']}; border-bottom: 1px solid {t['border']}; spacing: 6px; padding: 4px 6px; }}
    QToolButton {{ padding: 4px 10px; border-radius: 6px; border: 1px solid {t['btn_border']}; color: {t['text']};
                   background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['btn_top']}, stop:1 {t['btn_bot']}); }}
    QToolButton:hover {{ background: {t['btn_hover']}; border-color: {t['accent2']}; }}
    QToolButton:pressed {{ background: {t['btn_bot']}; }}
    QToolButton:checked {{ background: {t['accent2']}; color: white; font-weight: 600; border-color: {t['accent2']}; }}
    QToolButton:disabled {{ background: {t['dis_bg']}; color: {t['dis_text']}; border-color: {t['dis_border']}; }}
    QToolButton#important {{ font-weight: 600; color: {t['imp_text']}; border-color: {t['imp_border']};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['imp_top']}, stop:1 {t['imp_bot']}); }}
    QToolButton#important:hover {{ background: {t['imp_top']}; }}
    QStatusBar {{ background: {t['panel']}; color: {t['muted']}; border-top: 1px solid {t['border']}; }}
    QGroupBox {{ border: 1px solid {t['border']}; border-radius: 8px; margin-top: 12px; padding: 10px 8px 8px 8px;
                 background: {t['panel']}; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 6px; color: {t['text']};
                        font-weight: 600; background: {t['panel']}; }}
    /* optional buttons: raised, clearly a button (not a field) */
    QPushButton {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['btn_top']}, stop:1 {t['btn_bot']});
                   border: 1px solid {t['btn_border']}; border-radius: 6px; padding: 5px 12px; color: {t['text']};
                   font-weight: 400; min-height: 18px; }}
    QPushButton:hover {{ background: {t['btn_hover']}; border-color: {t['accent2']}; }}
    QPushButton:pressed {{ background: {t['btn_bot']}; border-color: {t['accent2']}; }}
    QPushButton:checked {{ background: {t['accent2']}; color: white; border-color: {t['accent2']}; }}
    QPushButton:focus {{ border-color: {t['accent2']}; }}
    /* important buttons: blue, bold */
    QPushButton#important, QPushButton#primary {{ font-weight: 600; color: {t['imp_text']}; border: 1px solid {t['imp_border']};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['imp_top']}, stop:1 {t['imp_bot']}); }}
    QPushButton#important:hover, QPushButton#primary:hover {{ background: {t['imp_top']}; border-color: {t['accent2']}; }}
    /* the main action of a panel: orange */
    QPushButton#accent {{ color: {t['acc_text']}; font-weight: 700; border: 1px solid {t['acc_border']};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['accent']}, stop:1 {t['acc_bot']}); }}
    QPushButton#accent:hover {{ background: {t['accent']}; border-color: {t['accent2']}; }}
    QPushButton#danger {{ background: {t['danger']}; color: white; font-weight: 700; border: 1px solid {t['danger']}; }}
    QPushButton#danger:hover {{ background: #f0595e; }}
    QPushButton#success {{ background: {t['ok']}; color: #0e1612; font-weight: 700; border: none; }}
    /* disabled: flat and grey, whatever the tier */
    QPushButton:disabled, QPushButton#important:disabled, QPushButton#primary:disabled, QPushButton#accent:disabled,
    QPushButton#danger:disabled, QPushButton#success:disabled {{
        background: {t['dis_bg']}; color: {t['dis_text']}; border: 1px solid {t['dis_border']}; font-weight: 400; }}
    QPushButton#pill {{ background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 11px;
                        padding: 2px 9px; font-size: 11px; }}
    QPushButton#pill:checked {{ background: {t['accent2']}; color: white; border-color: {t['accent2']}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
        background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 3px 6px;
        selection-background-color: {t['accent2']}; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1px solid {t['accent2']}; }}
    QComboBox QAbstractItemView {{ background: {t['panel2']}; border: 1px solid {t['border']};
                                   selection-background-color: {t['accent2']}; }}
    QTabWidget::pane {{ border: 1px solid {t['border']}; border-radius: 4px; background: {t['bg']}; }}
    QTabBar::tab {{ background: {t['panel2']}; padding: 6px 11px; border: 1px solid {t['border']};
                    border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px;
                    margin-right: 2px; color: {t['muted']}; }}
    QTabBar::tab:hover {{ color: {t['text']}; background: {t['hover']}; }}
    QTabBar::tab:selected {{ background: {t['panel']}; color: {t['text']}; font-weight: 600;
                             border-bottom: 2px solid {t['accent2']}; }}
    QTreeWidget, QTableWidget, QListWidget {{ background: {t['panel']}; border: 1px solid {t['border']};
                    border-radius: 5px; alternate-background-color: {t['panel2']}; }}
    QListWidget::item {{ padding: 5px 7px; border-radius: 4px; }}
    QListWidget::item:selected {{ background: {t['accent2']}; color: white; }}
    QHeaderView::section {{ background: {t['panel2']}; border: none; padding: 5px; font-weight: 600; }}
    QSlider::groove:horizontal {{ height: 6px; background: {t['panel2']}; border-radius: 3px;
                                  border: 1px solid {t['border']}; }}
    QSlider::sub-page:horizontal {{ background: {t['accent2']}; border-radius: 3px; }}
    QSlider::handle:horizontal {{ background: {t['panel']}; border: 2px solid {t['accent2']}; width: 12px;
                                  margin: -5px 0; border-radius: 7px; }}
    QProgressBar {{ border: 1px solid {t['border']}; border-radius: 5px; text-align: center;
                    background: {t['panel2']}; min-height: 16px; }}
    QProgressBar::chunk {{ background: {t['accent2']}; border-radius: 4px; }}
    QLabel#muted {{ color: {t['muted']}; font-size: 11px; }}
    QLabel#h1 {{ font-size: 16px; font-weight: 600; }}
    QLabel#helpPanel {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 6px; padding: 6px 8px;
                        color: {t['text']}; }}
    QLabel#h2 {{ font-size: 13px; font-weight: 600; color: {t['muted']}; padding-top: 2px; }}
    QLabel#tileTitle {{ font-size: 13px; font-weight: 600; }}
    QFrame#tile, QFrame#tilePrimary {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 6px; }}
    QFrame#tilePrimary {{ border-left: 3px solid {t['accent']}; }}
    QFrame#tile:hover, QFrame#tilePrimary:hover, QFrame#tile:focus, QFrame#tilePrimary:focus {{
        border-color: {t['accent2']}; background: {t['panel2']}; }}
    QListWidget#places {{ background: {t['panel']}; }}
    QPushButton#estop {{ background: {t['danger']}; color: white; font-weight: 700; font-size: 15px; border: none; }}
    QPushButton#estop:disabled {{ background: {t['panel2']}; color: {t['muted']}; border: 1px solid {t['border']}; }}
    QFrame#promptBox {{ background: {t['warn_bg']}; border: 1px solid {t['warn']}; border-radius: 6px; }}
    QLabel[changed="true"], QCheckBox[changed="true"] {{ color: {t['accent2']}; font-weight: 600; }}
    QGroupBox[training="true"] {{ border: 1px solid {t['accent']}; }}
    QGroupBox[training="true"]::title {{ color: {t['accent']}; }}
    QFrame#trainBanner {{ background: {t['panel']}; border: 1px solid {t['accent']}; border-left: 4px solid {t['accent']};
                          border-radius: 6px; }}
    QFrame#trainBanner[paused="true"] {{ border-color: {t['warn']}; }}
    QLabel#trainState {{ font-size: 13px; font-weight: 700; color: {t['accent']}; }}
    QLabel#trainNumbers {{ font-size: 12px; }}
    QLabel#badge {{ background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 10px;
                    padding: 2px 9px; font-size: 11px; font-weight: 600; color: {t['text']}; }}
    QLabel#badgeOk {{ background: {t['panel2']}; border: 1px solid {t['ok']}; border-radius: 10px;
                      padding: 2px 9px; font-size: 11px; font-weight: 600; color: {t['ok']}; }}
    QFrame#card {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 8px; }}
    /* project + trained model card (top of the settings panel) */
    QFrame#modelCard {{ background: {t['panel']}; border: 1px solid {t['border']}; border-left: 5px solid {t['border']};
                        border-radius: 6px; }}
    QFrame#modelCard[state="ok"] {{ border-left-color: {t['ok']}; }}
    QFrame#modelCard[state="other"] {{ border-left-color: {t['warn']}; }}
    QFrame#modelCard[state="run"] {{ border-left-color: {t['accent']}; }}
    QLabel#modelCardTitle {{ font-size: 13px; }}
    QLabel#modelCardState {{ font-size: 13px; font-weight: 700; color: {t['muted']}; }}
    QLabel#modelCardState[state="ok"] {{ color: {t['ok']}; }}
    QLabel#modelCardState[state="other"] {{ color: {t['warn']}; }}
    QLabel#modelCardState[state="run"] {{ color: {t['accent']}; }}
    QComboBox#modelCombo {{ font-weight: 700; border: 1px solid {t['accent2']}; }}
    QScrollArea {{ border: none; }}
    QScrollBar:vertical {{ background: {t['bg']}; width: 10px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {t['border']}; min-height: 24px; border-radius: 5px; margin: 2px; }}
    QScrollBar::handle:vertical:hover {{ background: {t['muted']}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
        subcontrol-origin: border; width: 16px; border-left: 1px solid {t['border']}; background: {t['panel2']}; }}
    QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 5px; }}
    QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 5px; }}
    QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {t['hover']}; }}
    QAbstractSpinBox::up-arrow {{ {chevron("up", t['text'])} width: 10px; height: 10px; }}
    QAbstractSpinBox::down-arrow {{ {chevron("down", t['text'])} width: 10px; height: 10px; }}
    QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ {chevron("up", t['muted'])} }}
    QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{ {chevron("down", t['muted'])} }}
    QAbstractSpinBox#plain {{ padding: 3px 3px; }}
    QAbstractSpinBox#plain::up-button, QAbstractSpinBox#plain::down-button {{ width: 0px; border: none; }}
    QAbstractSpinBox#plain::up-arrow, QAbstractSpinBox#plain::down-arrow {{ image: none; width: 0px; }}
    QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: top right; width: 18px;
                            border-left: 1px solid {t['border']}; }}
    QComboBox::down-arrow {{ {chevron("down", t['text'])} width: 10px; height: 10px; }}
    QComboBox::down-arrow:disabled {{ {chevron("down", t['muted'])} }}
    QTabBar QToolButton {{ background: {t['panel2']}; border: 1px solid {t['border']}; border-radius: 4px;
                           padding: 0; margin: 1px; }}
    QTabBar QToolButton:hover {{ background: {t['hover']}; }}
    QTabBar QToolButton::left-arrow {{ {chevron("left", t['text'])} }}
    QTabBar QToolButton::right-arrow {{ {chevron("right", t['text'])} }}
    QTabBar QToolButton::left-arrow:disabled {{ {chevron("left", t['muted'])} }}
    QTabBar QToolButton::right-arrow:disabled {{ {chevron("right", t['muted'])} }}
    QLabel, QCheckBox, QRadioButton {{ background: transparent; }}
    QCheckBox {{ spacing: 7px; }}
    QCheckBox::indicator, QAbstractItemView::indicator {{
        width: 14px; height: 14px; border: 1px solid {t['muted']}; border-radius: 3px; background: {t['panel2']}; }}
    QCheckBox::indicator:hover, QAbstractItemView::indicator:hover {{ border-color: {t['accent2']}; }}
    QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{
        background: {t['accent2']}; border-color: {t['accent2']}; {tick_img} }}
    QCheckBox::indicator:disabled {{ border-color: {t['border']}; background: {t['bg']}; }}
    QCheckBox::indicator:checked:disabled {{ background: {t['muted']}; border-color: {t['muted']}; }}
    QCheckBox:disabled {{ color: {t['muted']}; }}
    """


__all__ = [n for n in dir() if not n.startswith("_")]
