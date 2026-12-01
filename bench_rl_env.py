"""Reinforcement-learning tasks on the stepper bench (one motor + encoder + load on the shaft).

Two tasks (``cfg.bench_rl.task``):

* ``position`` - turn the shaft to a target angle (a new random target every 1.5-3 s, up to +-3 turns) as fast
  as possible and stop on it. Observation: angle error, encoder speed, last command.
* ``speed``    - make the shaft follow a speed reference that jumps between random values. Observation:
  reference now and 0.1 s ahead, encoder speed, last command.

The action is the shaft speed command (rad/s, scaled by ``max_cmd_rads``) - exactly what the bench Arduino
sketch accepts (``V <rad/s>``), so a trained policy can drive the real bench from the PC.

Why it is a real control problem: the synchronous stepper model (stepper_bench.StepperModel) loses steps when
the command jumps faster than the motor + load can follow (a step from 0 to ~30 rad/s stalls a 45 g omniwheel
at low supply voltage). A stall ends the episode with a penalty, so the policy must learn to ramp - and the
domain randomisation (load inertia x0.7-6, supply, friction, latency, encoder noise) makes it learn a ramp that
works on *your* bench without knowing its exact parameters.

The class follows the same protocol as BB8BalanceEnv (set_difficulty, get_render_state, xml, info['obs_full'],
info['episode_stats']) so the app's PPO training, evaluation, curriculum and grid view work unchanged.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

import stepper_bench as SB
from config_and_distributions import AppConfig, default_config

STALL_LAG_STEPS = 2.5            # rotor more than 2.5 full steps behind the field = lost synchronisation
RUNAWAY_RAD = 10 * 2 * math.pi   # position task: more than 10 turns from the target = run away (episode ends)


def obs_spec(cfg: AppConfig) -> Tuple[List[str], List[float]]:
    """Raw observation channel names and raw->normalised scales of the bench task."""
    vmax = cfg.bench_rl.max_cmd_rads
    if cfg.bench_rl.task == "speed":
        return (["ref_rads", "ref_ahead_rads", "enc_vel_rads", "prev_cmd_rads"],
                [1.0 / 60.0, 1.0 / 60.0, 1.0 / 40.0, 1.0 / vmax])
    return ["pos_err_rad", "enc_vel_rads", "prev_cmd_rads"], [1.0 / (2 * math.pi), 1.0 / 40.0, 1.0 / vmax]


ACTION_NAMES = ["shaft_cmd"]


def command_from_action(cfg: AppConfig, a: float, prev_cmd: float) -> float:
    """Policy output -> shaft speed command [rad/s]. 'delta': the network changes the command by at most
    max_step_rads per tick (it can still accelerate too hard for a heavy load - that is what it must learn)."""
    rl = cfg.bench_rl
    a = float(np.clip(a, -1.0, 1.0))
    if rl.action == "absolute":
        return a * rl.max_cmd_rads
    return float(np.clip(prev_cmd + a * rl.max_step_rads, -rl.max_cmd_rads, rl.max_cmd_rads))


def action_from_command(cfg: AppConfig, cmd: float, prev_cmd: float) -> float:
    """Inverse of command_from_action (used by the hand-written controllers)."""
    rl = cfg.bench_rl
    if rl.action == "absolute":
        return float(np.clip(cmd / rl.max_cmd_rads, -1, 1))
    return float(np.clip((cmd - prev_cmd) / rl.max_step_rads, -1, 1))


def error_unit(cfg: AppConfig) -> str:
    return "rad/s" if cfg.bench_rl.task == "speed" else "deg"


class GoalSchedule:
    """Random targets (position task) or speed references (speed task); shared by the simulated env and the
    closed-loop run on the real bench so both see the same kind of goals."""

    def __init__(self, rl, rng: np.random.Generator):
        self.rl, self.rng = rl, rng
        self.reset()

    def reset(self):
        self.ref = self.next_ref = 0.0
        self.target = 0.0
        self.next_t = 0.0
        self.new(0.0)

    def new(self, t: float):
        rl = self.rl
        self.next_t = t + float(self.rng.uniform(rl.hold_min_s, rl.hold_max_s))
        if rl.task == "speed":            # the next reference is known in advance -> 0.1 s preview
            self.ref = self.next_ref
            self.next_ref = 0.0 if self.rng.random() < 0.2 else \
                float(self.rng.uniform(-rl.speed_ref_max_rads, rl.speed_ref_max_rads))
        else:
            self.target = float(self.rng.uniform(-rl.target_turns, rl.target_turns)) * 2 * math.pi

    def advance(self, t: float):
        if t >= self.next_t:
            self.new(t)

    def goal(self) -> float:
        return self.ref if self.rl.task == "speed" else self.target

    def observe(self, t: float, enc_pos: float, enc_vel: float, prev_cmd: float) -> np.ndarray:
        """Raw observation (see obs_spec)."""
        if self.rl.task == "speed":
            ahead = self.ref if t + 0.1 < self.next_t else self.next_ref
            return np.array([self.ref, ahead, enc_vel, prev_cmd], np.float64)
        err = self.target - enc_pos
        return np.array([float(np.clip(err, -RUNAWAY_RAD, RUNAWAY_RAD)), enc_vel, prev_cmd], np.float64)

    def error(self, enc_pos: float, enc_vel: float) -> float:
        if self.rl.task == "speed":
            return abs(self.ref - enc_vel)
        return abs(math.degrees(self.target - enc_pos))


class StepperBenchRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[AppConfig] = None, seed: int = 0, training: bool = True):
        super().__init__()
        self.cfg = (cfg or default_config()).copy()
        self.cfg.model_type = "stepper_bench"
        self.rl = self.cfg.bench_rl
        self.task = self.rl.task
        self.training = training
        self.obs_names, scale = obs_spec(self.cfg)
        self.obs_scale = np.asarray(scale, np.float64)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (len(self.obs_names),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.motor = SB.StepperModel(self.cfg, seed)
        self.nominal = {"J_load": SB.load_inertia(self.cfg.bench), "v_scale": self.motor.v_scale,
                        "friction": self.cfg.bench.coulomb_friction_nm, "latency": self.cfg.bench.latency_s,
                        "noise": self.cfg.bench.encoder_noise_lsb}
        self.dt_ctrl = self.motor.dt_ctrl
        self.max_steps = int(round(self.rl.episode_s / self.dt_ctrl))
        self.difficulty = 1.0
        self.rng = np.random.default_rng(seed)
        self.xml = ""
        self.model_version = 1
        self._mj = None                      # MuJoCo model for the 3D view (built lazily)
        self.params: Dict[str, float] = {}
        self.reset(seed=seed)

    # ------------------------------------------------------------------ protocol shared with BB8BalanceEnv
    def set_difficulty(self, d: float) -> None:
        self.difficulty = float(min(1.0, max(0.0, d)))

    def set_target(self, *_a, **_k) -> None:
        pass

    def set_uncertainty(self, *_a, **_k) -> None:
        pass                                     # the bench has its own randomisation (bench_rl settings)

    def _lerp(self, nominal: float, lo: float, hi: float) -> float:
        return nominal + self.difficulty * (float(self.rng.uniform(lo, hi)) - nominal)

    def _randomize(self) -> None:
        m, b, rl, n = self.motor, self.motor.b, self.rl, self.nominal
        load_scale = self._lerp(1.0, rl.load_scale_min, rl.load_scale_max)
        m.J = self.cfg.robot.stepper_rotor_inertia + load_scale * max(n["J_load"], 1e-6)
        m.v_scale = self._lerp(n["v_scale"], rl.voltage_scale_min, rl.voltage_scale_max)
        m.damp = 2.0 * b.damping_ratio * math.sqrt(m.T_hold * SB.TEETH * m.J)
        b.coulomb_friction_nm = self._lerp(n["friction"], 0.001, rl.friction_max_nm)
        b.latency_s = self._lerp(n["latency"], 0.0, rl.latency_max_s)
        b.encoder_noise_lsb = self._lerp(n["noise"], 0.3, rl.encoder_noise_max_lsb)
        self.params = {"load_scale": load_scale, "inertia": m.J, "voltage_scale": m.v_scale,
                       "friction_nm": b.coulomb_friction_nm, "latency_s": b.latency_s,
                       "encoder_noise_lsb": b.encoder_noise_lsb}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.motor.rng = np.random.default_rng(seed + 1)
        self._randomize()
        self.motor.reset()
        self.motor.step(0.0)                 # first encoder sample defines the zero angle
        self.enc_zero = self.motor.enc_unwrapped
        self.t, self.k = 0.0, 0
        self.goal = GoalSchedule(self.rl, self.rng)
        self.prev_a = 0.0
        self.prev_cmd = 0.0
        self.fallen = False
        self.episode_return = 0.0
        self.errs: List[float] = []
        self.last = {"theta": 0.0}
        obs = self._observe()
        return self._norm(obs), {"obs_full": obs}

    # ------------------------------------------------------------------ dynamics
    def enc_pos(self) -> float:
        return self.motor.enc_unwrapped - self.enc_zero

    @property
    def target(self) -> float:
        return self.goal.target

    def _observe(self) -> np.ndarray:
        return self.goal.observe(self.t, self.enc_pos(), self.motor.enc_vel, self.prev_cmd)

    def _norm(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(obs * self.obs_scale, -10.0, 10.0).astype(np.float32)

    def error(self) -> float:
        """Task error in user units: degrees (position) or rad/s (speed)."""
        return self.goal.error(self.enc_pos(), self.motor.enc_vel)

    def step(self, action):
        a = float(np.clip(np.asarray(action, np.float64).reshape(-1)[0], -1.0, 1.0))
        cmd = command_from_action(self.cfg, a, self.prev_cmd)
        self.last = self.motor.step(cmd)
        self.prev_cmd = cmd
        self.t += self.dt_ctrl
        self.k += 1
        stalled = abs(self.last["lag_steps"]) > STALL_LAG_STEPS
        # reward: a sharp bonus near the goal + a penalty that keeps growing with the error (a signal everywhere)
        if self.task == "speed":
            e = abs(self.goal.ref - self.motor.enc_vel)
            r = 0.5 * math.exp(-e / 2.0) - 0.5 * e / 60.0
        else:
            e = abs(self.target - self.enc_pos())
            r = 0.5 * math.exp(-e / 0.2) - 0.5 * e / (6 * math.pi)
        r -= self.rl.w_smooth * abs(a - self.prev_a)
        self.prev_a = a
        self.errs.append(self.error())
        terminated = False
        runaway = self.task == "position" and e > RUNAWAY_RAD
        if stalled or runaway:
            self.fallen = True
            terminated = True
            r -= self.rl.stall_penalty
        self.goal.advance(self.t)
        truncated = self.k >= self.max_steps
        self.episode_return += r
        obs = self._observe()
        info = {"obs_full": obs, "time": self.t, "error": self.errs[-1], "stalled": stalled, "cmd_rads": cmd,
                "target": self.goal.goal(),
                "enc_pos": self.enc_pos(), "enc_vel": self.motor.enc_vel, "tilt_deg": self.errs[-1]}
        if terminated or truncated:
            info["episode_stats"] = self.episode_stats()
        return self._norm(obs), float(r), terminated, bool(truncated), info

    def episode_stats(self) -> Dict[str, float]:
        e = np.asarray(self.errs or [0.0])
        # keys shared with the robot env so the training plots / CSV work unchanged
        return {"return": float(self.episode_return), "survival_s": float(self.t),
                "mean_tilt_deg": float(e.mean()), "max_tilt_deg": float(e.max()),
                "final_target_dist": float(e[-1]), "fallen": bool(self.fallen),
                "missed_steps": float(self.fallen), "rms_error": float(np.sqrt((e ** 2).mean()))}

    # ------------------------------------------------------------------ 3D view
    def _ensure_mj(self):
        if self._mj is None:
            import mujoco
            xml, _c, _s = SB.bench_layout(self.cfg)
            self.xml = xml
            m = mujoco.MjModel.from_xml_string(xml)
            self._mj = (mujoco, m, mujoco.MjData(m))
        return self._mj

    def target_marker_pos(self, angle: float) -> np.ndarray:
        """World position of the load marker when the shaft is at ``angle`` (for the green target marker)."""
        _mujoco, m, d = self._ensure_mj()
        return SB.marker_world_pos(m, d, angle)

    def get_render_state(self) -> Dict[str, object]:
        mujoco, m, _d = self._ensure_mj()
        mocap = np.zeros((m.nmocap, 3))
        if m.nmocap:
            mocap[0] = self.target_marker_pos(self.target) if self.task == "position" else (0.0, 0.0, -1.0)
        return {"qpos": np.array([self.last.get("theta", 0.0)]), "mocap_pos": mocap, "time": self.t,
                "model_version": self.model_version, "tilt_deg": self.errs[-1] if self.errs else 0.0,
                "return": float(self.episode_return)}

    def close(self):
        self._mj = None


# ============================================================================
# Baseline controllers (what a careful engineer would write) and evaluation
# ============================================================================
class RampController:
    """Position: P-control with speed and acceleration limits. Speed: rate-limited reference following.
    Works on the *raw* observation like a trained policy (returns the normalised action)."""

    def __init__(self, cfg: AppConfig, accel: float = 300.0, v_max: float = 40.0, kp: float = 6.0):
        self.cfg = cfg
        self.task, self.vmax_cmd = cfg.bench_rl.task, cfg.bench_rl.max_cmd_rads
        self.accel, self.v_max, self.kp = accel, v_max, kp
        self.dt = 1.0 / cfg.bench.control_hz

    def reset(self):
        pass

    def __call__(self, obs_raw) -> np.ndarray:
        o = np.asarray(obs_raw, np.float64)
        prev = o[-1]
        want = o[1] if self.task == "speed" else float(np.clip(self.kp * o[0], -self.v_max, self.v_max))
        if self.task != "speed":     # brake in time: v <= sqrt(2 a |err|)
            want = float(np.sign(o[0]) * min(abs(want), math.sqrt(2 * self.accel * 0.8 * abs(o[0]))))
        step = self.accel * self.dt
        cmd = prev + float(np.clip(want - prev, -step, step))
        return np.array([action_from_command(self.cfg, cmd, prev)])


class NaiveController:
    """Goes for the goal as fast as the action allows (position: full speed towards the target) - shows why the
    acceleration matters."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.task, self.vmax_cmd = cfg.bench_rl.task, cfg.bench_rl.max_cmd_rads

    def reset(self):
        pass

    def __call__(self, obs_raw) -> np.ndarray:
        o = np.asarray(obs_raw, np.float64)
        want = o[0] if self.task == "speed" else float(np.clip(10.0 * o[0], -40.0, 40.0))
        return np.array([action_from_command(self.cfg, want, o[-1])])


def run_episode(policy: Callable, cfg: AppConfig, seed: int = 0, difficulty: float = 1.0,
                record: bool = False) -> Dict[str, object]:
    env = StepperBenchRLEnv(cfg, seed=seed, training=False)
    env.set_difficulty(difficulty)
    _, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    obs = info["obs_full"]
    rows = []
    for _ in range(env.max_steps):
        a = np.asarray(policy(obs), np.float64).reshape(-1)
        _, r, term, trunc, info = env.step(a)
        obs = info["obs_full"]
        if record:
            rows.append((info["time"], info["target"], info["enc_pos"], info["enc_vel"], info["cmd_rads"],
                         info["error"], env.last["theta"]))
        if term or trunc:
            break
    out = {"stats": env.episode_stats(), "params": dict(env.params)}
    if record:
        out["trace"] = np.array(rows)
    return out


def evaluate(policy: Callable, cfg: AppConfig, episodes: int = 8, seed: int = 777, difficulty: float = 1.0,
             max_seconds: Optional[float] = None) -> Dict[str, float]:
    """Same keys as rl_onnx_cpp_engine.evaluate_policy (survival / falls / ...) plus a task score."""
    c = cfg.copy()
    if max_seconds:
        c.bench_rl.episode_s = max_seconds
    surv, rms, stalls = [], [], 0
    for ep in range(episodes):
        st = run_episode(policy, c, seed + ep, difficulty)["stats"]
        surv.append(st["survival_s"])
        rms.append(st["rms_error"])
        stalls += int(st["fallen"])
    frac = float(np.mean(surv)) / c.bench_rl.episode_s
    norm = (np.mean(rms) / 360.0) if c.bench_rl.task == "position" else (np.mean(rms) / 30.0)
    score = 100.0 * frac - 30.0 * stalls / episodes - 40.0 * float(norm)
    return {"mean_survival_s": float(np.mean(surv)), "max_episode_s": c.bench_rl.episode_s, "falls": stalls,
            "episodes": episodes, "mean_max_tilt_deg": float(np.mean(rms)), "mean_drift_m": 0.0,
            "rms_error": float(np.mean(rms)), "error_unit": error_unit(c), "score": float(score)}


class HardwarePolicyRun:
    """Closed loop on the REAL bench: every encoder sample from the Arduino (100 Hz) -> observation -> policy ->
    'V <rad/s>' back to the sketch. Runs in a background thread; ``trace`` grows while it runs.

    The encoder direction is checked first (+3 rad/s for 0.3 s), so a mirrored magnet / encoder cannot turn the
    feedback positive. ``stop()`` (or the end of ``seconds``) commands zero speed and stops the stream."""

    def __init__(self, link, policy: Callable, cfg: AppConfig, seconds: Optional[float] = None, seed: int = 0):
        self.link, self.policy, self.cfg = link, policy, cfg
        self.rl = cfg.bench_rl
        self.seconds = float(seconds or 2 * self.rl.episode_s)
        self.goal = GoalSchedule(self.rl, np.random.default_rng(seed))
        self.trace: List[tuple] = []          # (t, goal, enc_pos, enc_vel, cmd, error)
        self.running = False
        self.error_text = ""
        self.sign = 1.0
        self._stop = False
        self._thread = None

    def start(self):
        import threading
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    def _samples(self, timeout: float = 0.2) -> List[dict]:
        import time as _t
        t_end = _t.time() + timeout
        out: List[dict] = []
        while not out and _t.time() < t_end and not self._stop:
            out = self.link.new_samples()
            if not out:
                _t.sleep(0.002)
        return out

    def _run(self):
        b = self.cfg.bench
        counts = 2 ** b.encoder_bits
        vmax = self.rl.max_cmd_rads
        try:
            self.link.send(f"MS {b.microsteps}")
            self.link.new_samples()
            # 1) encoder direction
            self.link.velocity(3.0)
            first, last, t0 = None, None, None
            import time as _t
            t_start = _t.time()
            unwrap = 0.0
            while _t.time() - t_start < 0.6 and not self._stop:
                for smp in self._samples():
                    if smp["enc_raw"] < 0:
                        continue
                    ang = smp["enc_raw"] * 2 * math.pi / counts
                    if last is not None:
                        unwrap += (ang - last + math.pi) % (2 * math.pi) - math.pi
                    last = ang
                    first = unwrap if first is None else first
            self.link.velocity(0.0)
            moved = unwrap - (first or 0.0)
            if abs(moved) < 0.2:
                raise RuntimeError("the encoder did not move while the motor turned (check the AS5600 magnet, "
                                   "motor power and wiring) - no answer from the bench sketch")
            self.sign = 1.0 if moved > 0 else -1.0
            _t.sleep(0.2)
            self.link.new_samples()
            # 2) closed loop
            pos, vel, prev_ang, prev_t, t_rel, cmd = 0.0, 0.0, None, None, 0.0, 0.0
            alpha = b.encoder_lpf_alpha
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            while not self._stop and t_rel < self.seconds:
                for smp in self._samples():
                    if smp["enc_raw"] < 0:
                        continue
                    ang = self.sign * smp["enc_raw"] * 2 * math.pi / counts
                    t = smp["t_s"]
                    if prev_ang is None:
                        prev_ang, prev_t = ang, t
                        continue
                    dt = max(1e-3, t - prev_t) if t > prev_t else 1.0 / b.control_hz
                    d = (ang - prev_ang + math.pi) % (2 * math.pi) - math.pi
                    prev_ang, prev_t = ang, t
                    pos += d
                    vel = alpha * d / dt + (1 - alpha) * vel
                    t_rel += dt
                    self.goal.advance(t_rel)
                    obs = self.goal.observe(t_rel, pos, vel, cmd)
                    a = float(np.clip(np.asarray(self.policy(obs), np.float64).reshape(-1)[0], -1, 1))
                    cmd = command_from_action(self.cfg, a, cmd)
                    self.link.velocity(cmd)
                    self.trace.append((t_rel, self.goal.goal(), pos, vel, cmd, self.goal.error(pos, vel)))
        except Exception as e:  # reported by the GUI
            self.error_text = f"{type(e).__name__}: {e}"
        finally:
            try:
                self.link.velocity(0.0)
                self.link.stop()
            except Exception:
                pass
            self.running = False

    def stats(self) -> Dict[str, float]:
        if not self.trace:
            return {}
        a = np.array(self.trace)
        return {"seconds": float(a[-1, 0]), "rms_error": float(np.sqrt((a[:, 5] ** 2).mean())),
                "max_error": float(a[:, 5].max()), "encoder_sign": self.sign}


def make_bench_env(config_dict: dict, rank: int = 0, seed: int = 0, training: bool = True):
    def _init():
        return StepperBenchRLEnv(AppConfig.from_dict(config_dict), seed=seed + 1000 * rank, training=training)
    return _init


if __name__ == "__main__":
    import time
    cfg = default_config()
    for task in ("position", "speed"):
        cfg.bench_rl.task = task
        for name, pol in (("naive", NaiveController(cfg)), ("ramp", RampController(cfg))):
            t0 = time.time()
            ev = evaluate(pol, cfg, episodes=8)
            print(f"{task:8s} {name:6s} stalls {ev['falls']}/8  rms error {ev['rms_error']:.1f} {ev['error_unit']}  "
                  f"score {ev['score']:.1f}  ({time.time() - t0:.1f}s)")


# ============================================================================
# "Do it yourself" kit: XML + environment + PPO scripts in one folder / zip
# ============================================================================
KIT_MODULES = ("config_and_distributions.py", "stepper_bench.py", "bench_rl_env.py")
KIT_SCRIPTS = ("README.md", "ppo_minimal.py", "train_sb3.py", "xml_env.py")


def _source_dir() -> str:
    import os
    import sys
    if getattr(sys, "frozen", False):                  # PyInstaller: data files live in _MEIPASS
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.dirname(os.path.abspath(__file__))


def write_kit_models(cfg: AppConfig, folder: str) -> List[str]:
    """MJCF files for your own experiments: the bench (with actuator + sensors), the validation rig, the robot."""
    import os
    from mjcf_generator import generate_bb8_xml, generate_validation_rig_xml
    os.makedirs(folder, exist_ok=True)
    out = []
    for name, xml in (("stepper_bench.xml", SB.bench_xml_standalone(cfg)),
                      ("validation_rig.xml", generate_validation_rig_xml(cfg)),
                      ("bb8_robot.xml", generate_bb8_xml(cfg))):
        p = os.path.join(folder, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(xml)
        out.append(p)
    return out


def build_diy_kit(cfg: AppConfig, out_dir: str) -> str:
    """bench_rl_kit_<time>.zip: XML models, the bench environment (+ the two modules it needs), PPO from scratch,
    the Stable-Baselines3 version, the XML-only env and a README. Uses the current bench settings."""
    import os
    import shutil
    import tempfile
    import zipfile
    from config_and_distributions import timestamp
    src = _source_dir()
    tmp = tempfile.mkdtemp(prefix="bench_kit_")
    root = os.path.join(tmp, "bench_rl_kit")
    os.makedirs(root)
    for f in KIT_MODULES:
        shutil.copy2(os.path.join(src, f), root)
    for f in KIT_SCRIPTS:
        shutil.copy2(os.path.join(src, "diy_ppo", f), root)
    write_kit_models(cfg, root)
    c = cfg.copy()
    c.model_type = "stepper_bench"
    c.workspace_dir = "workspace"
    c.save(os.path.join(root, "bench_config.json"))
    os.makedirs(out_dir, exist_ok=True)
    z = os.path.join(out_dir, f"bench_rl_kit_{timestamp()}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                full = os.path.join(dp, fn)
                zf.write(full, os.path.relpath(full, tmp))
    shutil.rmtree(tmp, ignore_errors=True)
    return z
