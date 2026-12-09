"""
stepper_bench.py - bare stepper + encoder bench (simulation, real-log analysis, identification)
===============================================================================================

The bench is the smallest piece of real hardware that can verify the simulator: one
JK42HS40-1704-83AF stepper driven by a TMC2208 (STEP/DIR), a magnetic encoder (AS5600) on the
rear shaft, and an optional load on the output shaft (the 58 mm omniwheel, a disc, or nothing).

Simulation model (``simulate``)
-------------------------------
Unlike the robot environment (which approximates each stepper as a stiff velocity servo), the bench
uses the **synchronous stepper model** so missed steps, stalls and rotor ringing appear exactly as on
real hardware::

    theta_cmd  = microstep-quantised integral of the commanded step rate (what the driver outputs)
    tau_motor  = T(w) * sin(50 * (theta_cmd - theta))       50 rotor teeth -> 200 full steps / rev
    tau_detent = -T_detent * sin(200 * theta)
    J * w_dot  = tau_motor + tau_detent - b*(w - w_field) - tau_coulomb*sign(w)
    T(w)       = holding torque * supply scale * speed derating (same curve as the robot env)

If the rotor lags more than half a tooth (2 full steps) it slips to the next tooth: 4 full steps are
lost at once - exactly what a real stepper does. The encoder is modelled as an AS5600 (12-bit
absolute angle + noise) read at the control rate and differentiated with the same low-pass
estimator the Jetson runner uses.

Real data (``load_trace_csv``) comes from ``arduino_stepper_bench.ino`` (live in the GUI or a CSV),
from ``jetson_control_loop.py --test bench`` or from ``tools/fake_bench_arduino.py``. Both traces are
analysed identically (``analyze``) and compared (``compare``); ``identify`` turns a real log into
configuration changes (latency, encoder noise, usable max speed).

The profile definitions (``profile_value``) are mirrored 1:1 in the Arduino sketch.
"""
from __future__ import annotations

import csv
import math
from typing import Dict, List, Optional

import numpy as np

from config_and_distributions import AppConfig, DP, StepperBenchConfig

FULL_STEPS = 200
TEETH = 50
FULL_STEP_RAD = 2 * math.pi / FULL_STEPS
TOOTH_RAD = 2 * math.pi / TEETH
PROFILES = ("step", "staircase", "ramp", "sine", "move")
PROFILE_HELP = {
    "step": "0 → +A → 0 → −A → 0: step responses forward and backward (latency, overshoot, missed steps)",
    "staircase": "5 equal speed levels up to A: speed ratio vs. speed, where steps start to get lost",
    "ramp": "triangle 0 → A → 0 over the duration: maximum speed before the motor stalls",
    "sine": "A·sin(2π f t): dynamic tracking / phase lag",
    "move": "turn exactly N revolutions at speed A, then stop: position accuracy (count the turns!)",
}


# ============================================================================
# Profiles (identical in arduino_stepper_bench.ino)
# ============================================================================
def profile_duration(b: StepperBenchConfig) -> float:
    if b.profile == "move":
        return b.revolutions * 2 * math.pi / max(abs(b.amplitude_rads), 1e-3) + 1.0
    return b.duration_s


def profile_value(name: str, t: float, amp: float, dur: float, freq: float = 1.0, revs: float = 5.0) -> float:
    """Commanded wheel speed [rad/s] at time t."""
    if name == "step":            # 0 | +A | 0 | -A | 0   (0.5 s pauses)
        seg = max(0.1, (dur - 1.5) / 2.0)
        if t < 0.5:
            return 0.0
        if t < 0.5 + seg:
            return amp
        if t < 1.0 + seg:
            return 0.0
        return -amp if t < 1.0 + 2 * seg else 0.0
    if name == "staircase":
        k = int(t / (dur / 6.0))
        return 0.0 if k <= 0 or k >= 6 else amp * k / 5.0
    if name == "ramp":
        half = dur / 2.0
        return amp * (t / half if t < half else max(0.0, (dur - t) / half))
    if name == "sine":
        return amp * math.sin(2 * math.pi * freq * t)
    if name == "move":
        return amp if t < revs * 2 * math.pi / max(abs(amp), 1e-3) else 0.0
    return 0.0


def profile_series(b: StepperBenchConfig) -> np.ndarray:
    dt = 1.0 / b.control_hz
    n = int(round(profile_duration(b) / dt))
    return np.array([profile_value(b.profile, k * dt, b.amplitude_rads, profile_duration(b), b.frequency_hz,
                                   b.revolutions) for k in range(n)])


# ============================================================================
# Simulation
# ============================================================================
def load_inertia(b: StepperBenchConfig) -> float:
    if b.load == "omniwheel":
        r = 0.029
        return 0.6 * b.omniwheel_mass_g / 1000.0 * r * r      # rollers sit at the rim
    if b.load == "disc":
        r = b.disc_diameter_mm / 2000.0
        return 0.5 * b.disc_mass_g / 1000.0 * r * r
    return 0.0


class StepperModel:
    """Synchronous stepper + load + AS5600 encoder, advanced one control tick at a time."""

    def __init__(self, cfg: AppConfig, seed: int = 0):
        b, rc = cfg.bench, cfg.robot
        self.b, self.rc = b, rc
        self.J = rc.stepper_rotor_inertia + load_inertia(b)
        self.T_hold = rc.stepper_holding_torque_nm
        self.v_scale = cfg.randomization.actuators.voltage_torque_scale.nominal()
        k = self.T_hold * TEETH
        self.damp = 2.0 * b.damping_ratio * math.sqrt(k * self.J)
        self.spr = FULL_STEPS * b.microsteps / (2 * math.pi)       # microsteps per rad
        self.dt_ctrl = 1.0 / b.control_hz
        self.n_sub = max(20, int(round(self.dt_ctrl / 1e-4)))
        self.dt = self.dt_ctrl / self.n_sub
        self.rng = np.random.default_rng(seed)
        # analog: the AS5600 OUT pin read by an SPI ADC -> the ADC sets the resolution; logs keep 12-bit units
        self.enc_counts = 2 ** (b.encoder_adc_bits if getattr(b, "encoder_interface", "i2c") == "analog"
                                else b.encoder_bits)
        self.log_counts = 2 ** b.encoder_bits
        self.reset()

    def reset(self):
        self.theta = 0.0
        self.omega = 0.0
        self.step_acc = 0.0          # signed microsteps issued so far (fractional accumulator)
        self.queue: List[float] = []
        self.enc_prev = None
        self.enc_unwrapped = 0.0
        self.enc_vel = 0.0
        self.torque = 0.0
        self.t = 0.0

    def torque_limit(self, w: float) -> float:
        """Pull-out torque: flat to the corner speed, linear to torque_at_max_frac at max speed (same curve as
        the robot env), then falling to zero at 2x max speed (assumption - the ramp test measures it)."""
        rc = self.rc
        s, wc, wm = abs(w), rc.stepper_corner_speed_rads, rc.stepper_max_speed_rads
        if s <= wm:
            frac = 1.0 - (1.0 - rc.stepper_torque_at_max_frac) * max(0.0, (s - wc) / max(wm - wc, 1e-6))
        else:
            frac = rc.stepper_torque_at_max_frac * max(0.0, 1.0 - (s - wm) / wm)
        return self.T_hold * self.v_scale * frac

    def step(self, cmd_rads: float) -> Dict[str, float]:
        b = self.b
        lat = int(round(b.latency_s / self.dt_ctrl))
        self.queue.append(cmd_rads)
        cmd = self.queue.pop(0) if len(self.queue) > lat else 0.0
        step_hz = float(round(cmd * self.spr))           # integer step frequency (like tone())
        w_field = step_hz / self.spr
        theta_q = 0.0
        for _ in range(self.n_sub):
            self.step_acc += step_hz * self.dt
            theta_q = math.floor(self.step_acc + 1e-9) / self.spr if self.step_acc >= 0 \
                else -math.floor(-self.step_acc + 1e-9) / self.spr
            tm = self.torque_limit(self.omega) * math.sin(TEETH * (theta_q - self.theta))
            td = -b.detent_torque_nm * math.sin(FULL_STEPS * self.theta)
            tau = tm + td - self.damp * (self.omega - w_field)   # damps oscillation about the rotating field
            if abs(self.omega) < 1e-4 and abs(tau) <= b.coulomb_friction_nm:
                self.omega = 0.0
            else:
                tau -= b.coulomb_friction_nm * (1.0 if self.omega > 0 else -1.0 if self.omega < 0 else math.copysign(1.0, tau))
                self.omega += tau / self.J * self.dt
            self.theta += self.omega * self.dt
            self.torque = tm
        self.t += self.dt_ctrl
        # AS5600 sample + the runner's velocity estimator
        raw = int(math.floor((self.theta % (2 * math.pi)) / (2 * math.pi) * self.enc_counts
                             + self.rng.normal(0.0, b.encoder_noise_lsb))) % self.enc_counts
        ang = raw * 2 * math.pi / self.enc_counts
        if self.enc_prev is None:
            d = 0.0
        else:
            d = (ang - self.enc_prev + math.pi) % (2 * math.pi) - math.pi
        self.enc_prev = ang
        self.enc_unwrapped += d
        self.enc_vel = b.encoder_lpf_alpha * d / self.dt_ctrl + (1 - b.encoder_lpf_alpha) * self.enc_vel
        theta_cmd = self.step_acc / self.spr
        return {"t": self.t, "cmd_rads": cmd_rads, "step_hz": step_hz, "theta_cmd": theta_cmd, "theta": self.theta,
                "omega": self.omega, "enc_raw": int(round(raw * self.log_counts / self.enc_counts)) % self.log_counts, "enc_pos": self.enc_unwrapped, "enc_vel": self.enc_vel,
                "lag_steps": (theta_q - self.theta) / FULL_STEP_RAD, "torque": self.torque}


def simulate(cfg: AppConfig, seed: int = 0, profile: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Run the configured (or a given) speed profile through the simulated bench."""
    m = StepperModel(cfg, seed)
    prof = profile_series(cfg.bench) if profile is None else profile
    rows = [m.step(float(c)) for c in prof]
    tr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    tr["t"] = tr["t"] - tr["t"][0]
    tr["lag_true_steps"] = tr["lag_steps"]
    tr["theta_cmd"] = tr["theta_cmd"] - tr["theta_cmd"][0]               # same reference as the hardware path
    tr["enc_pos"] = tr["enc_pos"] - tr["enc_pos"][0]
    tr["lag_steps"] = (tr["theta_cmd"] - tr["enc_pos"]) / FULL_STEP_RAD   # measured like the hardware
    tr["source"] = "simulation"
    return tr


# ============================================================================
# Real logs
# ============================================================================
CSV_FIELDS = ["t_s", "cmd_rads", "step_hz", "enc_raw", "magnet"]


def save_trace_csv(tr: Dict[str, np.ndarray], path: str) -> str:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        mag = tr.get("magnet", np.ones(len(tr["t"])))
        for i in range(len(tr["t"])):
            w.writerow([f"{tr['t'][i]:.4f}", f"{tr['cmd_rads'][i]:.5f}", f"{tr['step_hz'][i]:.1f}",
                        int(tr["enc_raw"][i]), int(mag[i])])
    return path


def trace_from_samples(samples: List[dict], cfg: AppConfig, encoder_sign: Optional[int] = None,
                       source: str = "hardware") -> Dict[str, np.ndarray]:
    """Build an analysis trace from raw samples {t_s, cmd_rads, step_hz, enc_raw, magnet}."""
    b = cfg.bench
    t = np.array([s["t_s"] for s in samples], float)
    cmd = np.array([s["cmd_rads"] for s in samples], float)
    hz = np.array([s["step_hz"] for s in samples], float)
    raw = np.array([s["enc_raw"] for s in samples], float)
    counts = 2 ** b.encoder_bits
    ang = raw * 2 * math.pi / counts
    d = np.zeros_like(ang)
    d[1:] = (np.diff(ang) + math.pi) % (2 * math.pi) - math.pi
    pos = np.cumsum(d)
    dt = np.diff(t, prepend=t[0] - 1.0 / b.control_hz)
    dt[dt <= 0] = 1.0 / b.control_hz
    spr = FULL_STEPS * b.microsteps / (2 * math.pi)
    theta_cmd = np.cumsum(hz * dt) / spr
    theta_cmd -= theta_cmd[0]
    if encoder_sign is None:   # auto-detect a mirrored encoder (sign convention check)
        encoder_sign = -1 if np.dot(pos, theta_cmd) < 0 else 1
    pos = encoder_sign * pos
    vel = np.zeros_like(pos)
    a = b.encoder_lpf_alpha
    for i in range(1, len(pos)):
        vel[i] = a * (pos[i] - pos[i - 1]) / dt[i] + (1 - a) * vel[i - 1]
    tr = {"t": t - t[0], "cmd_rads": cmd, "step_hz": hz, "theta_cmd": theta_cmd, "enc_raw": raw, "enc_pos": pos,
          "enc_vel": vel, "lag_steps": (theta_cmd - pos) / FULL_STEP_RAD,
          "magnet": np.array([s.get("magnet", 1) for s in samples]), "encoder_sign": encoder_sign,
          "source": source}
    return tr


def load_trace_csv(path: str, cfg: AppConfig) -> Dict[str, np.ndarray]:
    samples = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            samples.append({"t_s": float(row["t_s"]), "cmd_rads": float(row["cmd_rads"]),
                            "step_hz": float(row["step_hz"]), "enc_raw": float(row["enc_raw"]),
                            "magnet": int(float(row.get("magnet", 1) or 1))})
    if not samples:
        raise ValueError(f"{path}: no samples")
    return trace_from_samples(samples, cfg, source=path)


# ============================================================================
# Analysis, comparison, identification
# ============================================================================
def edge_latency(tr: Dict[str, np.ndarray], dt: float) -> float:
    """Median time from each command jump (> 2 rad/s) until the encoder speed crosses 50 % of the jump.
    Includes the encoder/estimator lag - compare against the simulator, which models the same chain."""
    cmd, vel = tr["cmd_rads"], tr["enc_vel"]
    lats = []
    for i in range(1, len(cmd)):
        jump = cmd[i] - cmd[i - 1]
        if abs(jump) < 2.0:
            continue
        target = vel[i - 1] + 0.5 * jump
        for k in range(i, min(len(cmd), i + int(0.5 / dt))):
            if (vel[k] - target) * np.sign(jump) >= 0:
                lats.append((k - i + 1) * dt)
                break
    return float(np.median(lats)) if lats else float("nan")


def analyze(tr: Dict[str, np.ndarray], cfg: AppConfig) -> Dict[str, float]:
    t, cmd, vel = tr["t"], tr["cmd_rads"], tr["enc_vel"]
    dt = 1.0 / cfg.bench.control_hz
    n_hold = max(3, int(0.3 / dt))
    steady = np.zeros(len(cmd), bool)
    for i in range(n_hold, len(cmd)):
        w = cmd[i - n_hold:i + 1]
        steady[i] = abs(cmd[i]) > 1.0 and np.ptp(w) < 1e-6
    ratio = float(np.dot(vel[steady], cmd[steady]) / np.dot(cmd[steady], cmd[steady])) \
        if steady.sum() > 5 else float("nan")             # least squares: works for +/- speeds
    noise = float(np.std(vel[steady] - cmd[steady] * (ratio if np.isfinite(ratio) else 1.0))) \
        if steady.sum() > 5 else float("nan")
    lat = edge_latency(tr, dt)
    lag = tr["lag_steps"]
    slip_idx = np.where(np.abs(lag) > 2.5)[0]
    stall_speed = float(abs(cmd[slip_idx[0]])) if len(slip_idx) else float("nan")
    end = max(1, int(0.3 / dt))
    return {"speed_ratio": ratio, "latency_s": lat, "tracking_rms_rads": float(np.sqrt(np.mean((vel - cmd) ** 2))),
            "max_lag_full_steps": float(np.max(np.abs(lag))) if len(lag) else 0.0,
            "final_error_full_steps": float(np.mean(lag[-end:])) if len(lag) else 0.0,
            "lost_sync": bool(len(slip_idx) > 0), "stall_speed_rads": stall_speed,
            "encoder_vel_noise_rads": noise,
            "turns_measured": float((tr["enc_pos"][-1] - tr["enc_pos"][0]) / (2 * math.pi)),
            "turns_commanded": float((tr["theta_cmd"][-1] - tr["theta_cmd"][0]) / (2 * math.pi))}


def compare(sim: Dict[str, float], real: Dict[str, float]) -> List[Dict[str, object]]:
    spec = [("speed_ratio", "Speed ratio (encoder / command)", 0.03, False),
            ("latency_s", "Latency command → encoder [s]", 0.03, False),
            ("tracking_rms_rads", "Speed tracking RMS error [rad/s]", 1.0, True),
            ("max_lag_full_steps", "Max rotor lag [full steps]", 1.5, False),
            ("final_error_full_steps", "Final position error [full steps]", 2.0, False),
            ("turns_measured", "Turns measured by the encoder", 0.02, True),
            ("encoder_vel_noise_rads", "Encoder velocity noise [rad/s]", 1.0, True)]
    rows = []
    for key, label, tol, rel in spec:
        s, r = sim.get(key), real.get(key)
        ok = None
        if s is not None and r is not None and np.isfinite(s) and np.isfinite(r):
            err = (r - s) / s if rel and abs(s) > 1e-9 else (r - s)
            ok = abs(err) <= tol
        rows.append({"key": key, "label": label, "sim": s, "real": r, "ok": ok})
    rows.append({"key": "lost_sync", "label": "Lost synchronism (missed steps)", "sim": sim.get("lost_sync"),
                 "real": real.get("lost_sync"), "ok": sim.get("lost_sync") == real.get("lost_sync")})
    return rows


def identify(real: Dict[str, float], cfg: AppConfig, real_trace: Optional[Dict[str, np.ndarray]] = None
             ) -> Dict[str, float]:
    """Model parameters suggested by a real bench log. With ``real_trace`` the simulator replays the exact
    same command series without extra latency, so only the *additional* real delay is attributed."""
    out: Dict[str, float] = {}
    if np.isfinite(real.get("latency_s", float("nan"))):
        base = 0.0
        if real_trace is not None:
            c0 = cfg.copy()
            c0.bench.latency_s = 0.0
            base = edge_latency(simulate(c0, profile=real_trace["cmd_rads"]), 1.0 / cfg.bench.control_hz)
            base = 0.0 if not np.isfinite(base) else base
        out["latency_s"] = max(0.0, real["latency_s"] - base)
    if np.isfinite(real.get("encoder_vel_noise_rads", float("nan"))):
        out["encoder_vel_noise_rads"] = real["encoder_vel_noise_rads"]
    ratio_ok = abs(abs(real.get("speed_ratio", 1.0)) - 1.0) <= 0.05 if np.isfinite(real.get("speed_ratio", 1.0)) else True
    if ratio_ok and real.get("lost_sync") and np.isfinite(real.get("stall_speed_rads", float("nan"))):
        out["max_speed_rads"] = 0.8 * real["stall_speed_rads"]   # (a speed-ratio error is not a stall)
    if np.isfinite(real.get("speed_ratio", float("nan"))):
        out["speed_ratio"] = real["speed_ratio"]
    return out


def apply_identified(cfg: AppConfig, ident: Dict[str, float]) -> List[str]:
    """Write identified parameters into the bench AND the robot randomisation (sim-to-real)."""
    ch = []
    hz = cfg.robot.control_hz
    if "latency_s" in ident:
        cfg.bench.latency_s = ident["latency_s"]
        steps = ident["latency_s"] * hz
        cfg.randomization.actuators.latency_steps = DP.uniform(max(0.0, steps - 0.5), steps + 1.5, "ctrl steps", 0, 10)
        ch.append(f"latency {ident['latency_s'] * 1000:.0f} ms -> bench + robot latency U({max(0, steps - 0.5):.1f}, "
                  f"{steps + 1.5:.1f}) control steps")
    if "encoder_vel_noise_rads" in ident:
        s = ident["encoder_vel_noise_rads"]
        cfg.randomization.imu.encoder_noise_std_rads = DP.uniform(0.5 * s, 1.5 * s, "rad/s", 0, 5)
        ch.append(f"encoder velocity noise -> U({0.5 * s:.3f}, {1.5 * s:.3f}) rad/s")
    if "max_speed_rads" in ident and ident["max_speed_rads"] < cfg.robot.stepper_max_speed_rads:
        cfg.robot.stepper_max_speed_rads = round(ident["max_speed_rads"], 1)
        ch.append(f"max wheel speed -> {cfg.robot.stepper_max_speed_rads} rad/s (80 % of the measured stall speed)")
    r = ident.get("speed_ratio")
    if r is not None and abs(abs(r) - 1.0) > 0.05:
        ch.append(f"WARNING speed ratio {r:.2f}: microstep setting (MS1/MS2) or encoder resolution does not match "
                  f"the configuration ({cfg.bench.microsteps} microsteps) - not changed automatically")
    return ch


# ============================================================================
# 3D model (visualisation; the shaft angle comes from the stepper model or the real encoder)
# ============================================================================
BENCH_MOUNTS = {
    "bracket": "Lying on an L-bracket (shaft horizontal)",
    "on_back": "Standing on its back (shaft up)",
    "free": "Free (only the rotation below)",
}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _axis_quat(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def bench_orientation(cfg: AppConfig):
    """World orientation (w, x, y, z) of the whole bench rig: mount preset, then rotate X, Y, Z (world axes)."""
    b = cfg.bench
    q = _axis_quat((1, 0, 0), -90.0) if b.mount == "on_back" else (1.0, 0.0, 0.0, 0.0)  # shaft (-y) -> +z
    for axis, deg in (((1, 0, 0), b.rotate_x_deg), ((0, 1, 0), b.rotate_y_deg), ((0, 0, 1), b.rotate_z_deg)):
        if deg:
            q = _quat_mul(_axis_quat(axis, deg), q)
    return q


def _prism_mesh(name, half, chamfer, half_len):
    """Octagonal prism (NEMA-style chamfered square) along y."""
    c, h = chamfer, half
    ring = [(h - c, h), (h, h - c), (h, -h + c), (h - c, -h), (-h + c, -h), (-h, -h + c), (-h, h - c), (-h + c, h)]
    verts = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for y in (-half_len, half_len) for x, z in ring)
    return f'<mesh name="{name}" vertex="{verts}"/>'


def _bench_rig(cfg: AppConfig) -> str:
    """Motor + encoder + rotor in the motor frame (motor centre at the origin, output shaft along -y)."""
    b = cfg.bench
    g = []
    add = g.append
    # --- NEMA17 body: chamfered aluminium end caps, black stator stack with lamination lines, label, screws
    add('<geom name="motor_front_cap" type="mesh" mesh="nema_cap" pos="0 -0.016 0" material="alu"/>')
    add('<geom name="motor_stack" type="mesh" mesh="nema_stack" material="stack"/>')
    for y in (-0.008, -0.004, 0.0, 0.004, 0.008):
        add(f'<geom type="mesh" mesh="nema_lam" pos="0 {y} 0" material="lam" contype="0" conaffinity="0"/>')
    add('<geom name="motor_rear_cap" type="mesh" mesh="nema_cap" pos="0 0.016 0" material="alu"/>')
    add('<geom name="motor_label" type="box" size="0.0002 0.0095 0.012" pos="0.02055 0 0" material="label" '
        'contype="0" conaffinity="0"/>')
    add('<geom type="box" size="0.0003 0.0095 0.0018" pos="0.02065 0 0.0085" rgba="0.12 0.3 0.65 1" '
        'contype="0" conaffinity="0"/>')
    for sx in (-1, 1):
        for sz in (-1, 1):
            add(f'<geom type="cylinder" size="0.0016 0.0005" pos="{0.0155 * sx} -0.0204 {0.0155 * sz}" '
                f'quat="0.7071 0.7071 0 0" material="screw" contype="0" conaffinity="0"/>')
    add('<geom name="motor_boss" type="cylinder" size="0.011 0.001" pos="0 -0.021 0" quat="0.7071 0.7071 0 0" '
        'material="alu"/>')
    # motor connector + 4 coloured leads
    add('<geom name="connector" type="box" size="0.0055 0.0035 0.0025" pos="0 0.0155 0.0225" material="pla"/>')
    for k, col in enumerate(("0.85 0.12 0.1", "0.1 0.3 0.85", "0.1 0.6 0.2", "0.06 0.06 0.06")):
        add(f'<geom type="capsule" fromto="{-0.0036 + 0.0024 * k:.4f} 0.0185 0.0225 {-0.0036 + 0.0024 * k:.4f} '
            f'0.034 0.0235" size="0.0009" rgba="{col} 1" contype="0" conaffinity="0"/>')
    # --- printed encoder carrier on the back: plate + 4 standoffs, AS5600 board with JST and leads
    add('<geom name="encoder_mount" type="box" size="0.023 0.002 0.023" pos="0 0.0225 0" material="pla"/>')
    for sx in (-1, 1):
        for sz in (-1, 1):
            add(f'<geom type="cylinder" size="0.0028 0.0068" pos="{0.0185 * sx} 0.0313 {0.0185 * sz}" '
                f'quat="0.7071 0.7071 0 0" material="pla"/>')
    add('<geom name="encoder_pcb" type="box" size="0.0115 0.0008 0.0115" pos="0 0.0328 0" material="pcb"/>')
    add('<geom name="encoder_chip" type="box" size="0.0025 0.0006 0.0025" pos="0 0.0314 0" rgba="0.04 0.04 0.05 1" '
        'contype="0" conaffinity="0"/>')
    add('<geom name="encoder_jst" type="box" size="0.0055 0.002 0.0025" pos="0 0.0356 -0.0075" material="pla" '
        'contype="0" conaffinity="0"/>')
    for k, col in enumerate(("0.85 0.12 0.1", "0.06 0.06 0.06", "0.95 0.8 0.1", "0.1 0.3 0.85")):
        x = -0.0036 + 0.0024 * k
        add(f'<geom type="capsule" fromto="{x:.4f} 0.0368 -0.0075 {x:.4f} 0.0375 -0.026" size="0.0007" '
            f'rgba="{col} 1" contype="0" conaffinity="0"/>')
    if b.mount == "bracket":    # printed L-bracket: front plate (shaft through), base plate, two gussets, screws
        add('<geom name="bracket_front" type="box" size="0.026 0.0016 0.0285" pos="0 -0.0218 -0.0055" material="pla"/>')
        add('<geom name="bracket_base" type="box" size="0.026 0.031 0.0016" pos="0 0.0076 -0.0324" material="pla"/>')
        for sx in (-1, 1):
            add(f'<geom type="box" size="0.0016 0.0145 0.0016" pos="{0.0244 * sx} -0.0132 -0.0226" '
                f'euler="-45 0 0" material="pla"/>')
        add('<geom type="cylinder" size="0.0118 0.0002" pos="0 -0.0236 0" quat="0.7071 0.7071 0 0" '
            'rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0"/>')
        add('<geom type="cylinder" size="0.0105 0.0004" pos="0 -0.0237 0" quat="0.7071 0.7071 0 0" material="alu" '
            'contype="0" conaffinity="0"/>')
        for sx in (-1, 1):
            for sz in (-1, 1):
                add(f'<geom type="cylinder" size="0.0026 0.0008" pos="{0.0155 * sx} -0.0241 {0.0155 * sz}" '
                    f'quat="0.7071 0.7071 0 0" material="screw" contype="0" conaffinity="0"/>')
        for sx in (-1, 1):
            for sy in (-0.012, 0.03):
                add(f'<geom type="cylinder" size="0.0028 0.0006" pos="{0.0185 * sx} {sy} -0.0304" '
                    f'material="screw" contype="0" conaffinity="0"/>')
    # --- rotor: front shaft with D-flat, load, rear shaft stub with the diametric magnet
    rollers = []
    if b.load == "omniwheel":   # 58 mm double-row omniwheel: white hub plates + rubber barrel rollers
        for row in range(2):
            for k in range(6):
                a = 2 * math.pi * (k + 0.5 * row) / 6
                tang = (-math.sin(a), 0.0, math.cos(a))
                y = 0.0065 if row else -0.0065
                rollers.append(f'<geom type="ellipsoid" size="0.0068 0.0068 0.0115" pos="{0.0222 * math.cos(a):.4f} '
                               f'{y:.4f} {0.0222 * math.sin(a):.4f}" zaxis="{tang[0]:.4f} {tang[1]:.4f} {tang[2]:.4f}" '
                               f'material="rubber" contype="0" conaffinity="0"/>')
            for k in range(6):   # hub bolts on the outer plate
                a = 2 * math.pi * (k + 0.25) / 6
                rollers.append(f'<geom type="cylinder" size="0.0013 0.0005" pos="{0.0145 * math.cos(a):.4f} -0.0148 '
                               f'{0.0145 * math.sin(a):.4f}" quat="0.7071 0.7071 0 0" material="screw" '
                               f'contype="0" conaffinity="0"/>')
        load = ('<geom name="load_hub_a" type="cylinder" size="0.0215 0.0018" pos="0 -0.0125 0" quat="0.7071 0.7071 0 0" '
                'material="hub" contype="0" conaffinity="0"/>'
                '<geom name="load_hub_mid" type="cylinder" size="0.019 0.0018" pos="0 0 0" quat="0.7071 0.7071 0 0" '
                'material="hub" contype="0" conaffinity="0"/>'
                '<geom name="load_hub_b" type="cylinder" size="0.0215 0.0018" pos="0 0.0125 0" quat="0.7071 0.7071 0 0" '
                'material="hub" contype="0" conaffinity="0"/>'
                '<geom name="load_boss" type="cylinder" size="0.006 0.016" quat="0.7071 0.7071 0 0" '
                'material="alu" contype="0" conaffinity="0"/>'
                '<geom type="cylinder" size="0.0012 0.0025" pos="0 0 0.0068" material="screw" '
                'contype="0" conaffinity="0"/>' + "".join(rollers))
    elif b.load == "disc":
        r = b.disc_diameter_mm / 2000.0
        load = (f'<geom name="load_disc" type="cylinder" size="{r:.4f} 0.004" quat="0.7071 0.7071 0 0" '
                f'material="alu" contype="0" conaffinity="0"/>'
                f'<geom type="cylinder" size="0.006 0.007" quat="0.7071 0.7071 0 0" material="alu" '
                f'contype="0" conaffinity="0"/>')
    else:
        load = ""
    marker_pos = {"omniwheel": "0 -0.0145 0.009", "disc": f"0 -0.0052 {0.6 * b.disc_diameter_mm / 2000.0:.4f}"}
    marker = (f'<geom name="load_marker" type="box" size="0.0025 0.0012 0.009" pos="{marker_pos[b.load]}" '
              f'rgba="1 0.55 0.1 1" contype="0" conaffinity="0"/>') if b.load in marker_pos else ""
    add(f"""<body name="rotor" pos="0 -0.022 0">
        <joint name="shaft" type="hinge" axis="0 1 0" damping="0"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <geom name="shaft_geom" type="cylinder" size="0.0025 0.012" pos="0 -0.012 0" quat="0.7071 0.7071 0 0" material="steel"/>
        <geom name="shaft_flat" type="box" size="0.0026 0.008 0.0006" pos="0 -0.014 0.0021" rgba="1 0.55 0.1 1"/>
        <geom type="cylinder" size="0.0025 0.0045" pos="0 0.0455 0" quat="0.7071 0.7071 0 0" material="steel"
              contype="0" conaffinity="0"/>
        <body name="load" pos="0 -0.032 0">{load}{marker}
        </body>
        <body name="magnet" pos="0 0.0505 0">
          <geom type="cylinder" size="0.003 0.0012" quat="0.7071 0.7071 0 0" rgba="0.7 0.12 0.12 1"
                contype="0" conaffinity="0"/>
          <geom type="box" size="0.0031 0.0013 0.0004" rgba="0.15 0.25 0.8 1" contype="0" conaffinity="0"/>
        </body>
      </body>""")
    return "\n      ".join(g)


def _bench_xml_at(cfg: AppConfig, pos) -> str:
    q = bench_orientation(cfg)
    return f"""<mujoco model="stepper_bench">
  <compiler angle="degree"/>
  <option timestep="0.001"/>
  <statistic center="0 -0.02 0.04" extent="0.25"/>
  <visual><global offwidth="1920" offheight="1200" azimuth="210" elevation="-20"/>
    <quality shadowsize="4096" offsamples="8"/><map znear="0.01" shadowclip="1.6"/>
    <headlight ambient="0.28 0.28 0.3" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.89 0.93" rgb2="0.38 0.42 0.48" width="256" height="256"/>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.6 0.52 0.43" width="16" height="16"/>
    <texture name="mat" type="2d" builtin="checker" rgb1="0.15 0.36 0.3" rgb2="0.15 0.36 0.3" mark="edge"
             markrgb="0.45 0.7 0.6" width="200" height="200"/>
    <material name="desk" texture="wood" rgba="1 1 1 1" specular="0.1"/>
    <material name="mat" texture="mat" texrepeat="100 100" texuniform="true" specular="0.05"/>
    <material name="alu" rgba="0.78 0.79 0.81 1" specular="0.9" shininess="0.8"/>
    <material name="steel" rgba="0.82 0.83 0.85 1" specular="1" shininess="0.9"/>
    <material name="screw" rgba="0.2 0.2 0.22 1" specular="0.6" shininess="0.6"/>
    <material name="stack" rgba="0.07 0.07 0.08 1" specular="0.35" shininess="0.4"/>
    <material name="lam" rgba="0.16 0.16 0.17 1" specular="0.2"/>
    <material name="label" rgba="0.88 0.88 0.86 1" specular="0.1"/>
    <material name="pla" rgba="0.96 0.96 0.95 1" specular="0.15" shininess="0.2"/>
    <material name="pcb" rgba="0.1 0.42 0.62 1" specular="0.5" shininess="0.5"/>
    <material name="hub" rgba="0.95 0.95 0.93 1" specular="0.25"/>
    <material name="rubber" rgba="0.1 0.1 0.11 1" specular="0.15" shininess="0.1"/>
    {_prism_mesh("nema_stack", 0.0205, 0.0035, 0.012)}
    {_prism_mesh("nema_cap", 0.021, 0.004, 0.004)}
    {_prism_mesh("nema_lam", 0.0207, 0.0036, 0.0003)}
  </asset>
  <worldbody>
    <light name="key" pos="0.25 -0.35 0.6" dir="-0.4 0.55 -1" directional="true" castshadow="true" diffuse="0.75 0.73 0.7"/>
    <light name="fill" pos="-0.4 0.2 0.4" dir="0.6 -0.3 -0.6" directional="true" castshadow="false" diffuse="0.25 0.27 0.32"/>
    <geom name="desk" type="plane" size="0.8 0.8 0.01" material="desk"/>
    <geom name="cutting_mat" type="box" size="0.15 0.11 0.001" pos="0.0 -0.02 0.001" material="mat"/>
    <body name="target_marker" mocap="true" pos="0 0 -1">
      <geom name="target_marker_geom" type="sphere" size="0.0045" rgba="0.2 0.95 0.45 0.9" contype="0" conaffinity="0"/>
    </body>
    <body name="motor" pos="{pos[0]:.7f} {pos[1]:.7f} {pos[2]:.7f}" quat="{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}">
      {_bench_rig(cfg)}
    </body>
  </worldbody>
</mujoco>"""


def bench_layout(cfg: AppConfig):
    """Bench MJCF with the rig resting on the cutting mat in any orientation.

    Returns (xml, view_center, view_size). The rig is built once at the origin, its lowest point over a full shaft
    revolution is measured and it is lifted onto the mat (top at z = 2 mm); the motor's centre is put above the
    mat's centre."""
    import mujoco
    import numpy as np
    m = mujoco.MjModel.from_xml_string(_bench_xml_at(cfg, (0.0, 0.0, 0.0)))
    d = mujoco.MjData(m)
    world = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("desk", "cutting_mat", "target_marker_geom")}
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        d.qpos[0] = ang
        mujoco.mj_kinematics(m, d)
        for gid in range(m.ngeom):
            if gid in world:
                continue
            c, h = m.geom_aabb[gid, :3], m.geom_aabb[gid, 3:]
            pts = d.geom_xpos[gid] + (c + signs * h) @ d.geom_xmat[gid].reshape(3, 3).T
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
    pos = (0.0, -0.02, 0.002 - lo[2])
    center = (hi + lo) / 2 + np.array(pos)
    return _bench_xml_at(cfg, pos), center, float(np.max(hi - lo))


def bench_xml(cfg: AppConfig) -> str:
    return bench_layout(cfg)[0]


def bench_xml_standalone(cfg: AppConfig) -> str:
    """The bench as a self-contained MuJoCo model for your own experiments (gymnasium MujocoEnv, mujoco.viewer):
    real rotor + load inertia, bearing friction, a torque-limited velocity servo standing in for the stepper
    driver, and shaft angle / speed / torque sensors.

    Note: a MuJoCo velocity actuator does NOT lose steps. The step-loss (stall) physics of the app lives in
    stepper_bench.StepperModel / bench_rl_env.py - use those to train controllers that must not stall."""
    b, rc = cfg.bench, cfg.robot
    J = rc.stepper_rotor_inertia + load_inertia(b)
    T = rc.stepper_holding_torque_nm
    xml = bench_xml(cfg)
    # nothing on the bench touches anything else: no contacts; inertia exactly J (not computed from the meshes)
    xml = xml.replace('<option timestep="0.001"/>', '<option timestep="0.001" integrator="implicitfast">'
                                                     '<flag contact="disable"/></option>')
    xml = xml.replace('<compiler angle="degree"/>', '<compiler angle="degree" inertiafromgeom="false"/>')
    xml = xml.replace('<inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>',
                      f'<inertial pos="0 0 0" mass="0.05" diaginertia="{0.6 * J:.4g} {J:.4g} {0.6 * J:.4g}"/>')
    xml = xml.replace('<joint name="shaft" type="hinge" axis="0 1 0" damping="0"/>',
                      f'<joint name="shaft" type="hinge" axis="0 1 0" damping="0" frictionloss="{b.coulomb_friction_nm:g}"/>')
    tail = f"""  <actuator>
    <!-- speed command [rad/s] -> torque-limited servo (stand-in for the TMC2208 + stepper) -->
    <velocity name="shaft_motor" joint="shaft" kv="0.02" ctrlrange="-60 60" forcerange="{-T:g} {T:g}"/>
  </actuator>
  <sensor>
    <jointpos name="shaft_angle" joint="shaft"/>
    <jointvel name="shaft_speed" joint="shaft"/>
    <actuatorfrc name="motor_torque" actuator="shaft_motor"/>
  </sensor>
</mujoco>"""
    head = (f"<!-- BB-8 RL Suite: stepper bench ({b.load}, {b.microsteps} microsteps), shaft inertia {J:.3g} kg m^2,\n"
            f"     holding torque {T:g} N m. Generated by stepper_bench.bench_xml_standalone(). The green ball\n"
            f"     'target_marker' is a mocap body you can move to show a target. -->\n")
    return head + xml.rsplit("</mujoco>", 1)[0] + tail


def marker_world_pos(model, data, angle: float) -> "np.ndarray":
    """World position just outside the load marker when the shaft is at ``angle`` (green target marker)."""
    import mujoco
    q0 = float(data.qpos[0])
    data.qpos[0] = angle
    mujoco.mj_kinematics(model, data)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "load_marker")
    if gid < 0:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "shaft_flat")
    p = data.geom_xpos[gid].copy()
    out = p - data.xpos[model.geom_bodyid[gid]]           # body origin lies on the shaft axis
    n = float(np.linalg.norm(out))
    data.qpos[0] = q0
    mujoco.mj_kinematics(model, data)
    return p + (out / n * 0.008 if n > 1e-9 else 0.0)


class StepperBenchSim:
    """Viewport driver for the GUI (manual speed slider / playback of traces)."""

    def __init__(self, cfg: AppConfig):
        import mujoco
        self.cfg = cfg.copy()
        self.xml, self.view_center, self.view_size = bench_layout(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.model_version = 1
        self.motor = StepperModel(self.cfg)
        self.last: Dict[str, float] = {}
        self._mj = mujoco
        mujoco.mj_forward(self.model, self.data)

    def reset(self):
        self.motor.reset()
        self.set_angle(0.0)

    def set_angle(self, theta: float):
        self.data.qpos[0] = theta
        self.data.time = self.motor.t
        self._mj.mj_kinematics(self.model, self.data)

    def step(self, cmd_rads: float) -> Dict[str, float]:
        self.last = self.motor.step(cmd_rads)
        self.set_angle(self.last["theta"])
        return self.last

    def set_marker(self, pos=None):
        """Green target marker (RL position task); None hides it below the desk."""
        if self.model.nmocap:
            self.data.mocap_pos[0] = (0.0, 0.0, -1.0) if pos is None else pos

    def get_render_state(self):
        return {"qpos": self.data.qpos.copy(), "mocap_pos": self.data.mocap_pos.copy(), "time": self.motor.t,
                "model_version": self.model_version}


# ============================================================================
# Serial link to arduino_stepper_bench.ino (or tools/fake_bench_arduino.py)
# ============================================================================
class BenchSerial:
    """Background reader for the bench sketch. ``samples`` grows while a test runs; ``ended`` flips on END."""

    def __init__(self, port: str, baud: int = 115200, handshake_s: float = 5.0):
        import queue
        import threading
        import time
        import serial
        self._time = time
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.samples: List[dict] = []
        self.messages: List[str] = []
        self.ended = False
        self.version = ""
        self._new = queue.Queue()
        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        t0 = time.time()                       # Uno/Nano reset on connect -> retry PING for a few seconds
        while not self.version and time.time() - t0 < handshake_s:
            self.send("PING")
            time.sleep(0.4)
        if not self.version:
            self.close()
            raise TimeoutError(f"{port}: no answer from the bench sketch (wrong port / sketch not uploaded?)")

    @staticmethod
    def list_ports() -> List[tuple]:
        try:
            from serial.tools import list_ports
            return [(p.device, p.description or "") for p in list_ports.comports()]
        except Exception:
            return []

    def _reader(self):
        buf = b""
        while not self._stop:
            try:
                chunk = self.ser.read(256)
            except Exception:
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line.decode(errors="replace").strip())

    def _handle(self, line: str):
        if not line:
            return
        p = line.split()
        if p[0] == "D" and len(p) >= 6:
            try:
                s = {"t_s": int(p[1]) / 1000.0, "cmd_rads": int(p[2]) / 1000.0, "step_hz": float(p[3]),
                     "enc_raw": float(p[4]), "magnet": int(p[5])}
            except ValueError:
                return
            with self._lock:
                self.samples.append(s)
            self._new.put(s)
        elif p[0] == "END":
            self.ended = True
        elif p[0] == "PONG":
            self.version = line
        else:
            self.messages.append(line[4:] if line.startswith("MSG ") else line)

    def send(self, line: str):
        self.ser.write((line.strip() + "\n").encode())
        self.ser.flush()

    def run_profile(self, b: StepperBenchConfig):
        with self._lock:
            self.samples = []
        self.ended = False
        self.send(f"MS {b.microsteps}")
        self._time.sleep(0.05)
        self.send(f"RUN {b.profile} {b.amplitude_rads:.4f} {b.duration_s:.3f} {b.frequency_hz:.4f} {b.revolutions:.4f}")

    def velocity(self, rads: float):
        self.ended = False
        self.send(f"V {rads:.4f}")

    def stop(self):
        self.send("STOP")

    def new_samples(self) -> List[dict]:
        out = []
        while not self._new.empty():
            out.append(self._new.get_nowait())
        return out

    def close(self):
        self._stop = True
        try:
            self.send("STOP")
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass
