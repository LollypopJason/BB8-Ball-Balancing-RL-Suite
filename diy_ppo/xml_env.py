"""Build your own environment from the XML alone (MuJoCo + gymnasium, nothing from the app).

    python xml_env.py          # random actions for 2 s, prints what the sensors see
    python xml_env.py --view   # same, in MuJoCo's interactive viewer (needs a display)

stepper_bench.xml contains the motor, the omniwheel, a speed-command actuator ('shaft_motor', torque-limited
like the real motor) and sensors (shaft_angle, shaft_speed, motor_torque). This env asks the shaft to turn to
random target angles - the same idea as bench_rl_env's 'position' task, but simpler:

  * MuJoCo's velocity actuator never loses steps, so there is no stall here. For a controller that must survive
    the real stepper's step loss, train on bench_rl_env.StepperBenchRLEnv (ppo_minimal.py / train_sb3.py).
  * Use it to learn how an XML becomes a gymnasium env, then make it harder yourself: random friction
    (model.dof_frictionloss), random inertia (model.body_inertia), noise on the sensors, delays...

It plugs straight into ppo_minimal.py's training loop: replace B.StepperBenchRLEnv(cfg, seed=...) with
XmlBenchEnv(seed=...).
"""
import argparse
import math
import os

import gymnasium as gym
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class XmlBenchEnv(gym.Env):
    def __init__(self, xml_path=os.path.join(HERE, "stepper_bench.xml"), seed=0, episode_s=8.0):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(0.01 / self.model.opt.timestep))     # 100 Hz control like the real bench
        self.max_steps = int(episode_s / 0.01)
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-10, 10, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        self.marker = self.model.body("target_marker").mocapid[0]

    def _obs(self):
        err = self.target - self.data.sensor("shaft_angle").data[0]
        return np.array([err / (2 * math.pi), self.data.sensor("shaft_speed").data[0] / 40.0, self.cmd / 60.0],
                        np.float32).clip(-10, 10)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.k, self.cmd = 0, 0.0
        self.target = float(self.rng.uniform(-3, 3)) * 2 * math.pi
        self.next_change = int(self.rng.uniform(150, 300))
        return self._obs(), {}

    def step(self, action):
        self.cmd = float(np.clip(self.cmd + 40.0 * float(np.clip(action[0], -1, 1)), -60, 60))   # like the app
        self.data.ctrl[0] = self.cmd
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        self.k += 1
        if self.k >= self.next_change:
            self.target = float(self.rng.uniform(-3, 3)) * 2 * math.pi
            self.next_change = self.k + int(self.rng.uniform(150, 300))
        e = abs(self.target - self.data.sensor("shaft_angle").data[0])
        reward = 0.5 * math.exp(-e / 0.2) - 0.5 * e / (6 * math.pi)
        return self._obs(), reward, False, self.k >= self.max_steps, {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args()
    env = XmlBenchEnv()
    obs, _ = env.reset(seed=0)
    if a.view:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(env.model, env.data) as v:
            while v.is_running():
                obs, r, term, trunc, _ = env.step(env.action_space.sample())
                v.sync()
                if trunc:
                    env.reset()
    else:
        for k in range(200):
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            if k % 50 == 0:
                print(f"t={k / 100:.1f}s  obs={np.round(obs, 3)}  reward={r:.3f}  "
                      f"torque={env.data.sensor('motor_torque').data[0]:.3f} N m")
