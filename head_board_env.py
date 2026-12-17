"""
head_board_env.py
=================

Physical test "head only" (Flat surface design plan): the BB-8 head, without the ball, stands on its three
omniwheels on a flat 2 x 2 m board that people tilt by hand. Two tasks (``cfg.head_board.task``):

* ``"hold"`` (default) - stay at the start position. The network also gets the X / Y difference between its
  position and the start, from **wheel-encoder odometry** (as the real head can measure it, not the true position).
* ``"climb"`` - drive uphill, using only the IMU.

Inputs (the plan): the head's X, Y, Z angular speed, acceleration and angle (IMU), plus for "hold" the position
difference to the start. Outputs: three wheel speed commands, like the main model.

Wheel model. On the ball each omniwheel spins about its axis ``m`` (see mjcf_generator.omniwheel_frames), so on a
flat surface it drives **tangentially** (direction ``t``) at radius L = R_ball * sin(zenith) from the head's axis:
a standard three-wheel holonomic ("kiwi") drive. Each wheel pushes the head along ``t`` with a traction force
limited by grip x its normal force; the rollers let it slide freely sideways. The steppers follow their speed
command (with the robot's acceleration limit), so on a steep board the wheels slip and the odometry drifts, as
on the real head.

The board rotation follows the plan: per axis a rate ~ N(0, sigma) clipped, a new one every second and whenever
that axis reaches its tilt limit (then pointing back). The plan gives the rates in rad/s; 15-25 rad/s would swing
the board from -30 to +30 deg in about 0.04 s, so they are taken as deg/s (``rate_sigma_degs``, adjustable).

Both reward functions (climb and hold) are computed every step, whatever task is trained (reward CSV export).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np

from config_and_distributions import GRAVITY, AppConfig, default_config

IMU_NAMES = ["imu_gx_rads", "imu_gy_rads", "imu_gz_rads", "imu_ax_ms2", "imu_ay_ms2", "imu_az_ms2",
             "imu_roll_rad", "imu_pitch_rad", "imu_yaw_rad"]
IMU_SCALES = [0.5, 0.5, 0.5, 1 / GRAVITY, 1 / GRAVITY, 1 / GRAVITY, 1 / 0.6, 1 / 0.6, 1 / math.pi]
POS_NAMES = ["pos_dx_m", "pos_dy_m"]           # position - start, start frame, from encoder odometry
POS_SCALES = [2.0, 2.0]
ACTION_NAMES = ["motor1", "motor2", "motor3"]
REWARD_FUNCTIONS = ("hold", "climb")
PAD_R = 0.006                                 # radius of the contact pads at the wheel contact points
FAR_PENALTY_CAP = 2.0                         # per step (0.2 x (e^(d/0.25) - 1) reaches it at d = 0.6 m)
FREE_WHEEL_DRAG = 2.0                         # N per m/s at the rim: a stepper with its driver off (bearings, detent)


def max_cmd(cfg: AppConfig) -> float:
    """Wheel speed [rad/s] at |action| = 1 for this task."""
    return float(getattr(cfg.head_board, "max_wheel_speed_rads", 0.0) or cfg.robot.stepper_max_speed_rads)


def obs_spec(cfg: AppConfig) -> Tuple[List[str], List[float]]:
    if cfg.head_board.task == "climb":
        return list(IMU_NAMES), list(IMU_SCALES)
    return IMU_NAMES + POS_NAMES, IMU_SCALES + POS_SCALES


def wheel_geometry(cfg: AppConfig):
    """Contact radius L, tangential drive directions t_i (head frame, 2D), wheel radius, contact points (2D)."""
    rc = cfg.robot
    th = math.radians(rc.zenith_angle_deg)
    L = rc.ball_radius_m * math.sin(th)
    az = [math.radians(a) for a in rc.wheel_azimuths_deg]
    t = np.array([[-math.sin(a), math.cos(a)] for a in az])
    p = np.array([[L * math.cos(a), L * math.sin(a)] for a in az])
    return L, t, rc.wheel_radius_m, p


def kiwi_matrix(cfg: AppConfig) -> np.ndarray:
    """wheel surface speeds (omega_i * r) = A @ (vx, vy, wz) in the head frame."""
    L, t, _r, _p = wheel_geometry(cfg)
    return np.column_stack([t[:, 0], t[:, 1], np.full(3, L)])


def _rot(roll: float, pitch: float) -> np.ndarray:
    """Board orientation: roll about world x, then pitch about the rolled y axis."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rx @ Ry


def build_xml(cfg: AppConfig) -> str:
    rc, hb = cfg.robot, cfg.head_board
    th = math.radians(rc.zenith_angle_deg)
    R = rc.ball_radius_m
    h_com = R * (1 - math.cos(th)) + rc.head_cog_height_m          # CoM above the wheel contact plane
    h_imu = R * (1 - math.cos(th)) + rc.imu_height_m
    m = rc.head_mass_kg
    hr = rc.head_radius_m
    ix = iy = 0.3 * m * hr * hr
    iz = 0.4 * m * hr * hr
    if any(v > 0 for v in rc.head_inertia_kgm2):
        ix, iy, iz = (v if v > 0 else d for v, d in zip(rc.head_inertia_kgm2, (ix, iy, iz)))
    L, t, rw, p = wheel_geometry(cfg)
    half = hb.board_size_m / 2
    pads, wheels = [], []
    for i, (pi, ti) in enumerate(zip(p, t)):
        pads.append(f'<geom name="pad{i}" type="sphere" size="{PAD_R}" pos="{pi[0]:.5f} {pi[1]:.5f} {PAD_R}" '
                    f'friction="0.03 0.002 0.0001" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001" '
                    f'rgba="0.15 0.15 0.15 1"/>')       # stiff: a 6 mm pad must not sink into the board   # rollers: free sideways
        # visual wheel: a disc whose axle is the tangent's normal in the plane (spins about m), tilted like on the ball
        n = np.array([math.sin(th) * pi[0] / L, math.sin(th) * pi[1] / L, math.cos(th)])
        tt = np.array([ti[0], ti[1], 0.0])
        ax = np.cross(n, tt)
        c = np.array([pi[0], pi[1], 0.0]) + rw * n
        wheels.append(f'<geom type="cylinder" size="{rw:.4f} 0.012" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
                      f'zaxis="{ax[0]:.5f} {ax[1]:.5f} {ax[2]:.5f}" contype="0" conaffinity="0" '
                      f'rgba="0.25 0.25 0.28 1" mass="0"/>')
    dome_z = h_com + 0.02
    return f"""<mujoco model="bb8_head_on_board">
  <option timestep="{rc.sim_timestep_s}" gravity="0 0 {-GRAVITY}" integrator="implicitfast"/>
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.72 0.62 0.48"
             rgb2="0.66 0.56 0.42"/>
    <material name="wood" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.35 0.40 0.48" rgb2="0.08 0.09 0.11" width="256"
             height="256"/>
    <material name="white" rgba="0.93 0.93 0.9 1"/>
    <material name="orange" rgba="0.95 0.5 0.1 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light pos="2 -2 3" dir="-0.5 0.5 -0.7" diffuse="0.4 0.4 0.4"/>
    <geom name="floor" type="plane" size="6 6 0.1" pos="0 0 -0.9" rgba="0.22 0.24 0.27 1" contype="0"
          conaffinity="0"/>
    <geom type="cylinder" size="0.04 0.44" pos="0 0 -0.46" rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0"/>
    <body name="board_x">
      <joint name="tilt_x" type="hinge" axis="1 0 0" limited="false"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <body name="board">
        <joint name="tilt_y" type="hinge" axis="0 1 0" limited="false"/>
        <inertial pos="0 0 -0.01" mass="50" diaginertia="17 17 33"/>
        <geom name="board" type="box" size="{half} {half} 0.03" pos="0 0 -0.03" material="wood"
              friction="1 0.005 0.0001"/>
        <site name="start" type="cylinder" size="0.03 0.0006" pos="0 0 0.0006" rgba="0.1 0.6 1 1"/>
        <site name="target" type="cylinder" size="0.045 0.0008" pos="0 0 0.0008" rgba="1 0.45 0.1 0.9"/>
      </body>
    </body>
    <body name="head" pos="0 0 0.001">
      <freejoint name="head_free"/>
      <inertial pos="{rc.head_cog_offset_x_m:.5f} {rc.head_cog_offset_y_m:.5f} {h_com:.5f}" mass="{m:.4f}"
                diaginertia="{ix:.6g} {iy:.6g} {iz:.6g}"/>
      {chr(10).join('      ' + g for g in pads)}
      {chr(10).join('      ' + g for g in wheels)}
      <geom type="cylinder" size="{hr * 0.95:.4f} 0.012" pos="0 0 {h_com - 0.03:.4f}" material="white"
            contype="0" conaffinity="0" mass="0"/>
      <geom type="sphere" size="{hr:.4f}" pos="0 0 {dome_z - hr * 0.3:.4f}" material="white" contype="0"
            conaffinity="0" mass="0"/>
      <geom type="cylinder" size="{hr * 1.001:.4f} 0.012" pos="0 0 {dome_z - hr * 0.2:.4f}" material="orange"
            contype="0" conaffinity="0" mass="0"/>
      <geom type="sphere" size="0.035" pos="{hr * 0.78:.4f} 0 {dome_z + hr * 0.25:.4f}" rgba="0.08 0.08 0.1 1"
            contype="0" conaffinity="0" mass="0"/>
      <site name="imu" pos="0 0 {h_imu:.5f}" size="0.01" rgba="0.1 0.8 0.2 1"/>
    </body>
  </worldbody>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
  </sensor>
</mujoco>
"""


def quat_to_rpy(q) -> Tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class HeadBoardEnv(gym.Env):
    """Gymnasium env of the head on a tilting board (see module doc). Observations normalised like the other
    tasks; ``info["obs_full"]`` holds the raw values (physical units) in ``obs_spec`` order."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[AppConfig] = None, seed: int = 0, training: bool = True):
        super().__init__()
        self.cfg = cfg or default_config()
        self.training = training
        self._rng = np.random.default_rng(seed)
        self.obs_names, scale = obs_spec(self.cfg)
        self.obs_scale = np.asarray(scale, np.float64)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (len(self.obs_names),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.difficulty = 1.0
        self.wheels_free = False                  # True: motors off, the wheels spin freely ("no controller")
        self.model_version = 0
        self._build()
        self.reset(seed=seed)

    # ------------------------------------------------------------------ model
    def _build(self) -> None:
        self.xml = build_xml(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qx, self.qy = m.jnt_qposadr[jid("tilt_x")], m.jnt_qposadr[jid("tilt_y")]
        self.vx, self.vy = m.jnt_dofadr[jid("tilt_x")], m.jnt_dofadr[jid("tilt_y")]
        self.head_q = m.jnt_qposadr[jid("head_free")]
        self.head_d = m.jnt_dofadr[jid("head_free")]
        self.head_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.board_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "board")
        self.target_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "target")
        self.pad_gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pad{i}") for i in range(3)]
        sid = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]
        self.s_quat, self.s_gyro, self.s_acc = sid("imu_quat"), sid("imu_gyro"), sid("imu_accel")
        rc = self.cfg.robot
        self.n_sub = max(1, int(round(1.0 / (rc.control_hz * rc.sim_timestep_s))))
        self.dt_ctrl = self.n_sub * rc.sim_timestep_s
        self.L, self.t2, self.rw, self.p2 = wheel_geometry(self.cfg)
        self.A = kiwi_matrix(self.cfg)
        self.Ainv = np.linalg.inv(self.A)
        self.max_steps = int(round(self.cfg.head_board.episode_s / self.dt_ctrl))
        self.model_version += 1

    def set_difficulty(self, d: float) -> None:
        self.difficulty = float(min(1.0, max(0.0, d)))

    def set_uncertainty(self, *_a, **_k) -> None:
        pass

    def set_target(self, *_a, **_k) -> None:
        pass

    # ------------------------------------------------------------------ episode
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        hb, rng, dif = self.cfg.head_board, self._rng, self.difficulty
        mujoco.mj_resetData(self.model, self.data)
        f0 = float(min(1.0, max(0.0, getattr(hb, "curriculum_start_frac", 0.3))))
        k = f0 + (1.0 - f0) * dif                 # curriculum: smaller, slower tilts first
        self.tilt_max = math.radians(hb.max_tilt_deg) * k
        self.rate_sigma = math.radians(hb.rate_sigma_degs) * k
        self.rate_clip = math.radians(hb.rate_clip_degs)
        self.ang = np.zeros(2)                    # board roll, pitch [rad]
        self.ang_goal = np.zeros(2)               # 'climb': the slope the board moves to
        self.rate = np.zeros(2)
        self.next_change = 0.0
        self.grip = hb.wheel_grip * float(rng.uniform(1.0 - 0.2 * dif, 1.0 + 0.1 * dif))
        imu = self.cfg.randomization.imu
        draw = lambda dp: float(dp.draw(rng, False)) * dif
        self.noise = {"rpy": draw(imu.orient_noise_std_rad), "gyro": draw(imu.gyro_noise_std_rads),
                      "acc": draw(imu.accel_noise_std_ms2), "enc": draw(imu.encoder_noise_std_rads)}
        self.wheel_w = np.zeros(3)                # wheel speeds [rad/s] (steppers: they follow the command)
        self.prev_cmd = np.zeros(3)
        self.normal = np.full(3, self.cfg.robot.head_mass_kg * GRAVITY / 3)
        self.t = 0.0
        self.step_count = 0
        self.fallen = False
        self.episode_return = 0.0
        self.returns_all = {k: 0.0 for k in REWARD_FUNCTIONS}
        self.step_rewards: Dict[str, float] = {}
        self.dists: List[float] = []
        self.climb_rates: List[float] = []
        self.head_tilts: List[float] = []         # head axis vs. board normal [rad], every step
        self.board_max = 0.0                      # largest board angle this episode [rad]
        self._apply_board(0.0)
        mujoco.mj_forward(self.model, self.data)
        self.next_change = 1e9                    # the board stays level while the head settles on its pads
        for _ in range(60):
            self._substep(np.zeros(3))
        self.data.time, self.t, self.next_change = 0.0, 0.0, 0.0
        self.start_board = self.pos_board()
        self.target = np.zeros(2)                 # target - start, start frame (= board frame: the head starts yaw 0)
        self.target_times = []
        if hb.task != "climb" and hb.target_max_m > 0:
            self._new_target()
            n = max(0, int(hb.target_moves))
            self.target_times = [hb.episode_s * (k + 1) / (n + 1) for k in range(n)]
        self.prev_dist = self.target_dist()
        self.odo = np.zeros(2)
        self.yaw0: Optional[float] = None
        obs = self._observe()
        return self._norm(obs), {"obs_full": obs}

    # ------------------------------------------------------------------ physics
    def _new_slope(self) -> None:
        """'climb': a new slope to drive up - random, or (head far from the centre) one whose uphill points back
        to the centre, as people tilting a board keep the head on it."""
        rng, hb = self._rng, self.cfg.head_board
        p = self.pos_board() if hasattr(self, "start_board") else np.zeros(2)
        if np.linalg.norm(p) > 0.25 * hb.board_size_m:
            ang = math.atan2(-p[1], -p[0]) + rng.uniform(-0.6, 0.6)
        else:
            ang = rng.uniform(-math.pi, math.pi)
        s = self.tilt_max * rng.uniform(0.4, 1.0)
        # board height z ~ y*roll - x*pitch: uphill (ux, uy) at slope s -> pitch = -s*ux, roll = s*uy
        self.ang_goal = np.clip([s * math.sin(ang), -s * math.cos(ang)], -self.tilt_max, self.tilt_max)

    def _apply_board(self, dt: float) -> None:
        if self.cfg.head_board.task == "climb":
            if self.t >= self.next_change:
                self._new_slope()
                self.next_change = self.t + self.cfg.head_board.climb_slope_hold_s
            if self.next_change > 1e8:                   # the head settles on its pads: the board stays level
                self.rate = np.zeros(2)
            elif dt > 0:                                 # towards the slope at the tilt speed, then hold it
                err = self.ang_goal - self.ang
                self.rate = np.clip(err / max(dt, 1e-9), -self.rate_sigma, self.rate_sigma)
                self.ang += self.rate * dt
            d = self.data
            d.qpos[self.qx], d.qpos[self.qy] = self.ang
            d.qvel[self.vx], d.qvel[self.vy] = self.rate
            return
        if dt > 0:
            self.ang += self.rate * dt
            for i in range(2):
                if abs(self.ang[i]) >= self.tilt_max:        # reached a limit: new rate, pointing back
                    self.ang[i] = math.copysign(self.tilt_max, self.ang[i])
                    r = abs(float(np.clip(self._rng.normal(0, self.rate_sigma), -self.rate_clip, self.rate_clip)))
                    self.rate[i] = -math.copysign(max(r, 0.05 * self.rate_sigma), self.ang[i])
            if self.t >= self.next_change:
                self.rate = np.clip(self._rng.normal(0, self.rate_sigma, 2), -self.rate_clip, self.rate_clip)
                self.next_change = self.t + self.cfg.head_board.rate_change_s
        d = self.data
        d.qpos[self.qx], d.qpos[self.qy] = self.ang
        d.qvel[self.vx], d.qvel[self.vy] = self.rate

    def _board_omega(self) -> np.ndarray:
        ry = _rot(self.ang[0], 0.0) @ np.array([0.0, 1.0, 0.0])
        return np.array([1.0, 0.0, 0.0]) * self.rate[0] + ry * self.rate[1]

    def _board_point_velocity(self, p: np.ndarray) -> np.ndarray:
        """Velocity of the board surface at world point p (rotation about the origin)."""
        return np.cross(self._board_omega(), p)

    def _substep(self, wheel_w: np.ndarray) -> None:
        """Wheel traction, solved implicitly: the three forces along the wheels' drive directions that make every
        wheel's slip zero after this step (gravity included), each capped at grip x its normal force (the free
        wheels are re-solved when one saturates). A held wheel holds until its grip runs out."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        Rh = d.xmat[self.head_bid].reshape(3, 3)
        com = d.xipos[self.head_bid]
        org = d.xpos[self.head_bid]
        v_lin = d.qvel[self.head_d:self.head_d + 3]               # free joint: velocity of the body origin (world)
        w_ang = d.qvel[self.head_d + 3:self.head_d + 6]          # free joint: angular velocity (body frame)
        v_rel_w = v_lin - self._board_point_velocity(org)
        vb = Rh.T @ v_rel_w                                       # head frame (x, y in the board plane)
        q = np.array([vb[0], vb[1], w_ang[2] - (Rh.T @ self._board_omega())[2]])
        slip = self.A @ q - wheel_w * self.rw
        g_b = Rh.T @ np.array([0.0, 0.0, -GRAVITY])
        mass = float(m.body_mass[self.head_bid])
        izz = float(m.body_inertia[self.head_bid][2]) + mass * float(np.sum((com - org)[:2] ** 2))
        Minv = np.diag([1.0 / mass, 1.0 / mass, 1.0 / izz])
        K = self.A @ Minv @ self.A.T
        rhs = -(slip / dt + self.A @ np.array([g_b[0], g_b[1], 0.0]))
        cap = self.grip * self.normal
        if self.wheels_free:                      # motors off: only the bearings' drag (no holding, no driving)
            f = np.zeros(3) - FREE_WHEEL_DRAG * (self.A @ q)
            sat = np.zeros(3, bool)
        else:
            f = np.linalg.solve(K, rhs)
            sat = np.abs(f) > cap
        for _ in range(2):
            if not sat.any():
                break
            f_s = np.clip(f, -cap, cap) * sat
            free = ~sat
            if free.any():
                f[free] = np.linalg.solve(K[np.ix_(free, free)], rhs[free] - K[np.ix_(free, sat)] @ f_s[sat])
            f[sat] = f_s[sat]
            sat = sat | (np.abs(f) > cap + 1e-9)
        f = np.clip(f, -cap, cap)
        F_tot, T_tot = np.zeros(3), np.zeros(3)
        for i in range(3):
            p_w = org + Rh @ np.array([self.p2[i, 0], self.p2[i, 1], 0.0])
            F = f[i] * (Rh @ np.array([self.t2[i, 0], self.t2[i, 1], 0.0]))
            F_tot += F
            T_tot += np.cross(p_w - com, F)
        d.xfrc_applied[self.head_bid, :3] = F_tot
        d.xfrc_applied[self.head_bid, 3:] = T_tot
        self._apply_board(m.opt.timestep)
        mujoco.mj_step(m, d)
        self.t += m.opt.timestep
        # normal force of each pad (for the traction limit next substep)
        n = np.zeros(3)
        f6 = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            for i, g in enumerate(self.pad_gid):
                if (c.geom1 == g or c.geom2 == g) and (c.geom1 == self.board_gid or c.geom2 == self.board_gid):
                    mujoco.mj_contactForce(m, d, k, f6)
                    n[i] += max(0.0, f6[0])
        # contact forces of point contacts chatter from step to step; the wheel's grip does not: low-pass (~20 ms)
        cap = 2.0 * self.cfg.robot.head_mass_kg * GRAVITY
        self.normal = 0.9 * self.normal + 0.1 * np.clip(n, 0.0, cap)

    # ------------------------------------------------------------------ state
    def pos_board(self) -> np.ndarray:
        """Head position in board coordinates (x, y on the board surface)."""
        Rb = _rot(*self.ang)
        return (Rb.T @ self.data.xpos[self.head_bid])[:2].copy()

    def _new_target(self) -> None:
        hb, rng = self.cfg.head_board, self._rng
        lo, hi = sorted((max(0.0, hb.target_min_m), max(0.0, hb.target_max_m)))
        lim = hb.board_size_m / 2 - 0.25                  # inside the board, away from its edges
        for _ in range(20):
            r, a = rng.uniform(lo, hi), rng.uniform(-math.pi, math.pi)
            tgt = self.odo_true() + r * np.array([math.cos(a), math.sin(a)])
            if np.all(np.abs(self.start_board + tgt) < lim):
                break
        self.target = np.clip(self.start_board + tgt, -lim, lim) - self.start_board
        self.model.site_pos[self.target_sid, :2] = self.start_board + self.target

    def odo_true(self) -> np.ndarray:
        """True head position - start (board frame)."""
        return self.pos_board() - self.start_board

    def target_dist(self) -> float:
        """True distance from the head to the target [m] (to the start position when there is no target)."""
        return float(np.linalg.norm(self.odo_true() - getattr(self, "target", np.zeros(2))))

    def wheel_off_board(self) -> bool:
        """A wheel left the board surface (past an edge): the episode ends there, before the head can hang
        over the edge and swing under the board."""
        Rb = _rot(*self.ang)
        half = self.cfg.head_board.board_size_m / 2
        return any(max(abs(p[0]), abs(p[1])) > half for p in (Rb.T @ self.data.geom_xpos[g] for g in self.pad_gid))

    def head_tilt_on_board(self) -> float:
        """Angle between the head's axis and the board normal [rad]."""
        zh = self.data.xmat[self.head_bid].reshape(3, 3)[:, 2]
        zb = _rot(*self.ang)[:, 2]
        return math.acos(max(-1.0, min(1.0, float(zh @ zb))))

    def _velocity_rel_board(self) -> np.ndarray:
        d = self.data
        return d.qvel[self.head_d:self.head_d + 3] - self._board_point_velocity(d.xpos[self.head_bid])

    def _observe(self) -> np.ndarray:
        d, rng, nz = self.data, self._rng, self.noise
        rpy = np.array(quat_to_rpy(d.sensordata[self.s_quat:self.s_quat + 4])) + rng.normal(0, nz["rpy"] + 1e-12, 3)
        gyro = d.sensordata[self.s_gyro:self.s_gyro + 3] + rng.normal(0, nz["gyro"] + 1e-12, 3)
        acc = d.sensordata[self.s_acc:self.s_acc + 3] + rng.normal(0, nz["acc"] + 1e-12, 3)
        self.enc_vel = self.wheel_w + rng.normal(0, nz["enc"] + 1e-12, 3)
        # odometry, as on the head: wheel speeds -> (vx, vy, wz) in the head frame -> start frame via the IMU yaw
        if self.yaw0 is None:
            self.yaw0 = float(rpy[2])
        else:
            v = self.Ainv @ (self.enc_vel * self.rw)
            a = float(rpy[2]) - self.yaw0
            self.odo += self.dt_ctrl * np.array([math.cos(a) * v[0] - math.sin(a) * v[1],
                                                 math.sin(a) * v[0] + math.cos(a) * v[1]])
        obs = np.concatenate([gyro, acc, rpy])
        if self.cfg.head_board.task != "climb":                 # head - target, from the encoders (start frame)
            obs = np.concatenate([obs, self.odo - getattr(self, "target", np.zeros(2))])
        return obs.astype(np.float64)

    def _norm(self, obs: np.ndarray) -> np.ndarray:
        return np.clip(obs * self.obs_scale, -10.0, 10.0).astype(np.float32)

    # ------------------------------------------------------------------ rewards
    def _rewards(self) -> Dict[str, Tuple[float, Dict[str, float]]]:
        """Both reward functions from the true state (rewards may use what the robot cannot measure)."""
        hb = self.cfg.head_board
        v = self._velocity_rel_board()
        speed = float(np.linalg.norm(v))
        climb_rate = float(v[2])                         # height gained by driving on the board [m/s]
        r_climb = hb.climb_weight * climb_rate
        t_climb = {"climb": r_climb}
        if speed < hb.slow_speed_ms and r_climb > 0:     # too slow: half the reward
            t_climb["climb"] = 0.5 * r_climb
        if speed > hb.fast_speed_ms:                     # exponential per 0.01 m/s, capped at the fall penalty
            x = min(hb.fast_growth * (speed - hb.fast_speed_ms) / 0.01, 50.0)   # (e^22 at 0.6 m/s otherwise)
            t_climb["too_fast"] = -min(hb.fast_penalty * (math.exp(x) - 1), hb.fall_penalty)
        dist = self.target_dist()
        t_hold = {"close": hb.hold_weight * math.exp(-dist / max(hb.hold_scale_m, 1e-6)),
                  "progress": hb.progress_weight * (self.prev_dist - dist),
                  # exponential with distance, capped (uncapped, one wild exploration episode 1.8 m out cost
                  # -260 a step and swamped what PPO could learn from all the others)
                  "far": -min(hb.far_penalty * (math.exp(min(dist / max(hb.far_scale_m, 1e-6), 50.0)) - 1),
                              FAR_PENALTY_CAP)}
        if dist < hb.overshoot_radius_m:                 # moving away from the target while already there
            t_hold["still"] = -hb.still_weight * float(np.mean(np.abs(self.prev_cmd)))   # and no creeping
            Rb = _rot(*self.ang)
            away = Rb[:, :2] @ (self.odo_true() - self.target)
            n = np.linalg.norm(away)
            if n > 1e-6:
                t_hold["overshoot"] = -hb.overshoot_weight * max(0.0, float(v @ (away / n)))
        self.prev_dist = dist
        self.dists.append(dist)
        self.climb_rates.append(climb_rate)
        self.last_speed = speed
        return {"hold": (float(sum(t_hold.values())), t_hold), "climb": (float(sum(t_climb.values())), t_climb)}

    # ------------------------------------------------------------------ step
    def step(self, action):
        rc = self.cfg.robot
        a = np.clip(np.asarray(action, dtype=np.float64).ravel()[:3], -1.0, 1.0)
        a = np.where(np.abs(a) < self.cfg.head_board.cmd_deadband, 0.0, a)   # same on the Jetson runner
        if self.target_times and self.t >= self.target_times[0]:              # the target moves
            self.target_times.pop(0)
            self._new_target()
            self.prev_dist = self.target_dist()
        lim = float(getattr(rc, "max_wheel_accel_rads2", 0.0) or 0.0)
        if lim > 0:                                       # same acceleration limit as the robot / Jetson runner
            da = lim * self.dt_ctrl / max(max_cmd(self.cfg), 1e-6)
            a = self.prev_cmd + np.clip(a - self.prev_cmd, -da, da)
        self.prev_cmd = a
        self.wheel_w = a * max_cmd(self.cfg)
        for _ in range(self.n_sub):
            self._substep(self.wheel_w)
        self.step_count += 1
        obs = self._observe()
        rw = self._rewards()
        hb = self.cfg.head_board
        off = self.wheel_off_board()
        tilt = self.head_tilt_on_board()
        self.head_tilts.append(tilt)
        self.board_max = max(self.board_max, float(np.max(np.abs(self.ang))))
        tipped = tilt > math.radians(45.0)
        bad = not np.all(np.isfinite(self.data.qpos))
        fell = off or tipped or bad
        self.fallen = self.fallen or fell
        self.step_rewards = {k: v[0] - (hb.fall_penalty if fell else 0.0) for k, v in rw.items()}
        task = "climb" if hb.task == "climb" else "hold"
        reward = self.step_rewards[task]
        self.reward_all = rw
        for k, v in self.step_rewards.items():
            self.returns_all[k] += v
        self.episode_return += reward
        terminated = fell
        truncated = self.step_count >= self.max_steps and not terminated
        info = {"obs_full": obs, "reward_all": dict(self.step_rewards)}
        if not self.training:                             # the app's 3D view / plots / reward CSV
            info.update({"time": self.t, "reward_terms_all": {k: dict(v[1]) for k, v in rw.items()},
                         "reward_terms": dict(rw[task][1]), "board_deg": np.degrees(self.ang).tolist(),
                         "pos_board": self.pos_board().tolist(), "odometry": self.odo.tolist(),
                         "speed": self.last_speed, "fallen": fell, "wheel_cmd": self.wheel_w.copy(),
                         "enc_vel": self.enc_vel.copy()})
        if terminated or truncated:
            info["episode_stats"] = self.episode_stats()
        if bad:
            mujoco.mj_resetData(self.model, self.data)
        return self._norm(obs), float(reward), terminated, bool(truncated), info

    def episode_stats(self) -> Dict[str, float]:
        dist = np.asarray(self.dists or [0.0])
        cr = np.asarray(self.climb_rates or [0.0])
        ht = np.degrees(np.asarray(self.head_tilts or [0.0]))
        # keys shared with the robot env so the training plots / CSV work unchanged. The tilt is the HEAD's
        # tilt on the board (how much it rocks on its wheels), not the board angle
        return {"return": float(self.episode_return), "survival_s": float(self.step_count * self.dt_ctrl),
                "mean_tilt_deg": float(ht.mean()), "max_tilt_deg": float(ht.max()),
                "board_limit_deg": float(math.degrees(self.tilt_max)),
                "board_max_deg": float(math.degrees(self.board_max)),
                "final_target_dist": float(dist[-1]), "fallen": bool(self.fallen), "missed_steps": 0.0,
                "mean_dist_m": float(dist.mean()), "max_dist_m": float(dist.max()),
                "mean_climb_ms": float(cr.mean()),
                **{f"return_{k}": float(v) for k, v in self.returns_all.items()}}

    # ------------------------------------------------------------------ app hooks
    def get_render_state(self) -> Dict[str, object]:
        d = self.data
        return {"qpos": d.qpos.copy(), "mocap_pos": d.mocap_pos.copy(), "time": float(d.time),
                "model_version": self.model_version, "tilt_deg": math.degrees(self.head_tilt_on_board()),
                "return": float(self.episode_return)}

    def console_snapshot(self) -> Dict[str, object]:
        return {"ep": 0, "t": round(self.t, 2), "tilt": round(float(np.degrees(np.abs(self.ang)).max()), 2),
                "ret": round(float(self.episode_return), 1), "last": None, "shifted": False, "push": 0.0,
                "draw": {"ball": 0.0, "head": float(self.cfg.robot.head_mass_kg), "slope": 0.0, "latency": 0,
                         "volt": 1.0}}

    def close(self):
        pass


# ============================================================================ hand-written baselines
class HoldController:
    """To the target (the start when there is none): speed towards it proportional to the odometry offset
    (<= 0.12 m/s), no yaw."""

    def __init__(self, cfg: AppConfig, gain: float = 2.0, vmax: float = 0.12):
        self.cfg, self.gain, self.vmax = cfg, gain, vmax
        self.A = kiwi_matrix(cfg)
        self.reset()

    def reset(self):
        self.yaw0 = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        yaw, e = float(obs[8]), -np.asarray(obs[9:11], float)
        if self.yaw0 is None:
            self.yaw0 = yaw
        v = self.gain * e
        n = np.linalg.norm(v)
        if n > self.vmax:
            v *= self.vmax / n
        a = yaw - self.yaw0                               # start frame -> head frame
        vb = np.array([math.cos(a) * v[0] + math.sin(a) * v[1], -math.sin(a) * v[0] + math.cos(a) * v[1], 0.0])
        rc = self.cfg.robot
        return np.clip(self.A @ vb / rc.wheel_radius_m / max_cmd(self.cfg), -1, 1)


class ClimbController:
    """Uphill at a fixed speed: the uphill direction in the head frame from the IMU's roll and pitch."""

    def __init__(self, cfg: AppConfig, speed: float = 0.10):
        self.cfg, self.speed = cfg, speed
        self.A = kiwi_matrix(cfg)

    def reset(self):
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        r, p = float(obs[6]), float(obs[7])               # IMU roll / pitch (clean; the accelerometer shakes with
        g = np.array([-math.sin(p), math.sin(r) * math.cos(p)])   # the wheel contacts): world "up" in the head
        n = np.linalg.norm(g)                             # frame, its x/y part points up the slope
        if n < math.sin(math.radians(2.0)):               # board (almost) flat: stand still
            return np.zeros(3)
        v = self.speed * g / n
        rc = self.cfg.robot
        return np.clip(self.A @ np.array([v[0], v[1], 0.0]) / rc.wheel_radius_m / max_cmd(self.cfg), -1, 1)


def baseline(cfg: AppConfig):
    return ClimbController(cfg) if cfg.head_board.task == "climb" else HoldController(cfg)


class HeldController:
    """Motors on, every wheel commanded to 0 rad/s: the steppers hold, the head only moves when a wheel slips."""
    name = "Motors on, wheels held still"

    def reset(self):
        pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(3)


class RawController(HeldController):
    """No controller at all: motors off, the wheels spin freely (only bearing drag) - the head rolls downhill."""
    name = "No controller (motors off, wheels free)"
    wheels_free = True


def run_episode(policy: Callable, env: "HeadBoardEnv", seed: int) -> Dict[str, float]:
    """One episode with ``policy`` (same seed = same board motion for every controller)."""
    env.wheels_free = bool(getattr(policy, "wheels_free", False))
    _o, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    obs = info["obs_full"]
    for _k in range(env.max_steps):
        _o, _r, term, trunc, info = env.step(policy(obs))
        obs = info["obs_full"]
        if term or trunc:
            break
    return env.episode_stats()


def summarize(stats: List[Dict[str, float]], cfg: AppConfig) -> Dict[str, float]:
    """Averages of run_episode results + the task score used to pick the best network during training."""
    n = max(1, len(stats))
    mean = lambda k: float(np.mean([st[k] for st in stats])) if stats else 0.0
    falls = sum(int(st["fallen"]) for st in stats)
    frac = mean("survival_s") / cfg.head_board.episode_s
    if cfg.head_board.task == "climb":
        score = 100.0 * frac - 30.0 * falls / n + 1000.0 * mean("mean_climb_ms")   # 1 cm/s up = +10
    else:
        score = 100.0 * frac - 30.0 * falls / n - 100.0 * mean("mean_dist_m")
    return {"mean_survival_s": mean("survival_s"), "max_episode_s": cfg.head_board.episode_s, "falls": falls,
            "episodes": len(stats), "mean_max_tilt_deg": mean("max_tilt_deg"), "mean_head_tilt_deg":
            mean("mean_tilt_deg"), "mean_drift_m": mean("mean_dist_m"), "final_dist_m": mean("final_target_dist"),
            "mean_climb_ms": mean("mean_climb_ms"), "board_max_deg": mean("board_max_deg"),
            "mean_return": mean("return"), "score": float(score)}


def evaluate(policy: Callable, cfg: AppConfig, episodes: int = 8, seed: int = 777, difficulty: float = 1.0,
             max_seconds: Optional[float] = None) -> Dict[str, float]:
    """Same keys as rl_onnx_cpp_engine.evaluate_policy, plus a task score (hold: distance; climb: climb rate)."""
    c = cfg.copy()
    if max_seconds:
        c.head_board.episode_s = max_seconds
    env = HeadBoardEnv(c, seed=seed, training=False)
    env.set_difficulty(difficulty)
    return summarize([run_episode(policy, env, seed + ep) for ep in range(episodes)], c)


def teacher_dataset(cfg: AppConfig, n_samples: int, noise: float = 0.25, seed: int = 0,
                    difficulty: float = 0.0) -> Dict[str, np.ndarray]:
    """Warm start: the hand-written controller drives (its commands + noise, so the data also shows how to recover)
    and labels every state with its clean command. X = normalised inputs as the network sees them."""
    env = HeadBoardEnv(cfg, seed=seed, training=True)
    env.set_difficulty(difficulty)
    teacher = baseline(cfg)
    rng = np.random.default_rng(seed)
    X, Y, R, E = [], [], [], []
    ep = 0
    while len(X) < n_samples:
        o, info = env.reset(seed=seed * 7919 + ep)
        teacher.reset()
        obs = info["obs_full"]
        for _k in range(env.max_steps):
            a = np.asarray(teacher(obs), np.float64)
            X.append(o)
            Y.append(a)
            o, r, term, trunc, info = env.step(np.clip(a + rng.normal(0, noise, 3), -1, 1))
            obs = info["obs_full"]
            R.append(r)
            E.append(ep)
            if term or trunc or len(X) >= n_samples:
                break
        ep += 1
    return {"X": np.asarray(X, np.float32), "Y": np.asarray(Y, np.float32), "R": np.asarray(R, np.float32),
            "E": np.asarray(E, np.int64)}


def make_head_board_env(config_dict: dict, rank: int = 0, seed: int = 0, training: bool = True):
    def _init():
        return HeadBoardEnv(AppConfig.from_dict(config_dict), seed=seed + 1000 * rank, training=training)
    return _init


__all__ = ["HeadBoardEnv", "HoldController", "ClimbController", "baseline", "evaluate", "make_head_board_env",
           "obs_spec", "ACTION_NAMES", "REWARD_FUNCTIONS", "kiwi_matrix", "wheel_geometry", "build_xml"]
