"""
replay.py
=========

Compare a real robot run with the simulator ("how big is the sim-to-real gap?").

The Jetson runner writes ``jetson_run_log.csv`` (t, loop_us, roll, pitch, yaw, gx, gy, gz, enc1..3, cmd1..3,
odo_x, odo_y; angles in rad, rates in rad/s, cmd = commanded wheel speed in rad/s). For short windows along the
run the simulator is put into the logged state (attitude, rotation rates, ball speed) and then driven with exactly
the wheel commands the real robot got. How far the simulated tilt drifts from the real one within a window
measures how well the model predicts this robot - independent of the controller.

``replay_log(cfg, path)`` -> ReplayResult (pure Python); ``ReplayDialog`` (gui_addons) shows it.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config_and_distributions import AppConfig

LOG_COLUMNS = ["t", "roll", "pitch", "yaw", "gx", "gy", "gz", "enc1", "enc2", "enc3", "cmd1", "cmd2", "cmd3",
               "odo_x", "odo_y"]


def load_run_log(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    missing = [c for c in LOG_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is not a Jetson run log (missing columns: {', '.join(missing)})")
    out = {c: np.array([float(r[c]) for r in rows]) for c in LOG_COLUMNS}
    out["t"] = out["t"] - out["t"][0]
    return out


def write_run_log(path: str, log: Dict[str, np.ndarray]) -> str:
    """Same format as the Jetson runner (used by tests / to export simulated runs)."""
    n = len(log["t"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "loop_us"] + LOG_COLUMNS[1:])
        for i in range(n):
            w.writerow([f"{log['t'][i]:.4f}", "0"] + [f"{log[c][i]:.5f}" for c in LOG_COLUMNS[1:]])
    return path


@dataclass
class ReplayResult:
    t: np.ndarray
    real_roll: np.ndarray
    real_pitch: np.ndarray
    segments: List[Dict[str, np.ndarray]] = field(default_factory=list)   # t, roll, pitch of each sim window
    window_s: float = 0.5
    rms_tilt_deg: float = 0.0          # RMS of (sim - real) roll/pitch over all windows
    end_error_deg: float = 0.0         # mean error at the END of a window (how far the prediction drifts)
    worst_end_error_deg: float = 0.0

    def summary(self) -> str:
        return (f"{len(self.segments)} windows of {self.window_s:g} s: tilt error {self.rms_tilt_deg:.2f}° RMS, "
                f"{self.end_error_deg:.2f}° after {self.window_s:g} s on average (worst {self.worst_end_error_deg:.2f}°)")


def _smooth(x: np.ndarray, n: int = 5) -> np.ndarray:
    if len(x) < n:
        return x
    k = np.ones(n) / n
    y = np.convolve(np.pad(x, (n // 2, n // 2), mode="edge"), k, mode="valid")
    return y[:len(x)]


def _set_state(env, roll, pitch, yaw, gyro, v_xy, xy):
    """Ball at xy rolling with v_xy, head at the logged attitude and (body-frame) rotation rate."""
    import mujoco
    from bb8_gym_env import rpy_to_quat
    if getattr(env, "roller_mode", False):
        raise ValueError("Log replay needs the fast wheel model (turn off 'detailed omniwheel rollers')")
    d = env.data
    R = env.structural.ball_radius
    d.qvel[:] = 0.0
    a = env.ball_jadr
    d.qpos[a:a + 2] = xy                                     # height stays as the reset put it (on the floor)
    d.qpos[a + 3:a + 7] = (1.0, 0.0, 0.0, 0.0)
    q = rpy_to_quat(roll, pitch, yaw)
    d.qpos[env.hb_qadr:env.hb_qadr + 4] = q
    bd = env.ball_dadr
    w_ball = np.array([-v_xy[1], v_xy[0], 0.0]) / max(R, 1e-6)    # rolling without slip
    d.qvel[bd:bd + 2] = v_xy
    d.qvel[bd + 3:bd + 6] = w_ball
    # the head hangs on the ball: its joint rate is the measured body rate minus the ball spin (head frame)
    Rh = np.zeros(9)
    mujoco.mju_quat2Mat(Rh, np.asarray(q, float))
    d.qvel[env.hb_dadr:env.hb_dadr + 3] = np.asarray(gyro, float) - Rh.reshape(3, 3).T @ w_ball
    mujoco.mj_forward(env.model, d)


def replay_log(cfg: AppConfig, log, window_s: float = 0.5, stride_s: Optional[float] = None,
               max_windows: int = 60) -> ReplayResult:
    """``log``: a path or a dict from load_run_log. Exact nominal physics (no randomisation, no pushes)."""
    from bb8_gym_env import BB8BalanceEnv, quat_to_rpy
    if isinstance(log, str):
        log = load_run_log(log)
    c = cfg.copy()
    c.disturbance.enabled = False
    c.uncertainty.percent = 0.0
    c.episode.auto_reset_on_fall = False
    c.episode.detect_contact_loss = False
    c.episode.max_episode_s = 1e6
    env = BB8BalanceEnv(c, seed=0, training=False)
    env.set_difficulty(0.0)                                     # nominal values: what you entered
    t = log["t"]
    n_win = max(1, int(round(window_s / env.dt_ctrl)))
    stride = stride_s or window_s
    max_w = c.robot.stepper_max_speed_rads
    starts, t0 = [], 0.0
    while t0 + window_s <= t[-1] + 1e-9 and len(starts) < max_windows:
        starts.append(int(np.searchsorted(t, t0)))
        t0 += stride
    res = ReplayResult(t=t, real_roll=log["roll"], real_pitch=log["pitch"], window_s=window_s)
    errs, end_errs = [], []
    vx = np.gradient(log["odo_x"], t) if len(t) > 2 else np.zeros_like(t)
    vy = np.gradient(log["odo_y"], t) if len(t) > 2 else np.zeros_like(t)
    # start states from lightly smoothed samples (sensor noise would otherwise kick every prediction off)
    sm = {k: _smooth(log[k]) for k in ("roll", "pitch", "gx", "gy", "gz")}
    for i0 in starts:
        env.reset(seed=0)
        _set_state(env, sm["roll"][i0], sm["pitch"][i0], log["yaw"][i0],
                   np.array([sm["gx"][i0], sm["gy"][i0], sm["gz"][i0]]),
                   np.array([vx[i0], vy[i0]]), np.array([log["odo_x"][i0], log["odo_y"][i0]]))
        env.prev_action = np.array([log[f"cmd{k}"][i0] for k in (1, 2, 3)]) / max_w
        # commands already on their way to the motors (actuator latency): the ones logged just before
        lat = int(env.p.get("latency", 0))
        env.cmd_queue.clear()
        for j in range(i0 - lat, i0):
            env.cmd_queue.append(np.array([log[f"cmd{k}"][max(j, 0)] for k in (1, 2, 3)]) / max_w)
        seg_t, seg_r, seg_p = [t[i0]], [sm["roll"][i0]], [sm["pitch"][i0]]
        for k in range(1, n_win + 1):
            tk = t[i0] + k * env.dt_ctrl
            j = min(len(t) - 1, int(np.searchsorted(t, tk - 0.5 * env.dt_ctrl)))
            cmd = np.array([log["cmd1"][j - 1 if j else 0], log["cmd2"][j - 1 if j else 0],
                            log["cmd3"][j - 1 if j else 0]]) / max_w
            env.step(np.clip(cmd, -1.0, 1.0)[env.act_idx])
            r, p, _y = quat_to_rpy(env.data.xquat[env.head_bid])
            seg_t.append(tk)
            seg_r.append(r)
            seg_p.append(p)
            er = math.degrees(r - float(np.interp(tk, t, log["roll"])))
            ep = math.degrees(p - float(np.interp(tk, t, log["pitch"])))
            errs.append(er * er + ep * ep)
            if k == n_win:
                end_errs.append(math.hypot(er, ep))
        res.segments.append({"t": np.array(seg_t), "roll": np.array(seg_r), "pitch": np.array(seg_p)})
    env.close()
    res.rms_tilt_deg = float(math.sqrt(np.mean(errs) / 2.0)) if errs else 0.0
    res.end_error_deg = float(np.mean(end_errs)) if end_errs else 0.0
    res.worst_end_error_deg = float(np.max(end_errs)) if end_errs else 0.0
    return res


def explain_gap(cfg: AppConfig, log, percent: float = 10.0, window_s: float = 0.5, params=None,
                progress=None) -> List[Dict[str, object]]:
    """Which entered value, changed by -x % or +x %, makes the simulator match the log better?
    Returns rows {label, base, minus, plus, best_sign, gain} sorted by how much the error drops (best first).
    A clear winner is a hint to re-measure that value; it is not a full system identification."""
    from sensitivity import PARAMS, changed_config
    if isinstance(log, str):
        log = load_run_log(log)
    params = params or PARAMS
    total = 1 + 2 * len(params)
    if progress and progress(0, total, "your values") is False:
        return []
    base = replay_log(cfg, log, window_s).rms_tilt_deg
    rows, done = [], 1
    for label, kind, path, span in params:
        errs = {}
        for sign in (-1.0, 1.0):
            if progress and progress(done, total, f"{label} {'-' if sign < 0 else '+'}{percent:g} %") is False:
                return sorted(rows, key=lambda r: -r["gain"])
            errs[sign] = replay_log(changed_config(cfg, kind, path, span, sign, percent), log, window_s).rms_tilt_deg
            done += 1
        best = min(errs, key=errs.get)
        rows.append({"label": label, "base": base, "minus": errs[-1.0], "plus": errs[1.0],
                     "best_sign": best, "gain": base - errs[best]})
    if progress:
        progress(total, total, "done")
    return sorted(rows, key=lambda r: -r["gain"])


def simulated_run_log(cfg: AppConfig, controller, seconds: float = 6.0, seed: int = 1) -> Dict[str, np.ndarray]:
    """A run of the simulator in the Jetson log format (for testing the comparison end to end)."""
    from bb8_gym_env import BB8BalanceEnv
    c = cfg.copy()
    c.disturbance.enabled = False
    c.uncertainty.percent = 0.0                     # the exact robot (as replay_log simulates it)
    env = BB8BalanceEnv(c, seed=seed, training=False)
    env.set_difficulty(0.0)
    env.reset(seed=seed)
    if hasattr(controller, "reset"):
        controller.reset()
    out = {k: [] for k in LOG_COLUMNS}
    max_w = c.robot.stepper_max_speed_rads
    obs = env._observe()
    for k in range(int(seconds / env.dt_ctrl)):
        a = np.asarray(controller(obs), dtype=np.float64)
        rpy, gyro = obs[0:3], obs[3:6]
        xy = env.ball_pos()[:2]
        for name, val in zip(LOG_COLUMNS, [k * env.dt_ctrl, *rpy, *gyro, *obs[9:12], *(a * max_w), *xy]):
            out[name].append(float(val))
        _, _, term, trunc, info = env.step(a[env.act_idx] if len(a) == 3 else a)
        obs = info["obs_full"]
        if term:
            break
    env.close()
    return {k: np.array(v) for k, v in out.items()}


__all__ = ["load_run_log", "write_run_log", "replay_log", "explain_gap", "simulated_run_log", "ReplayResult", "LOG_COLUMNS"]
