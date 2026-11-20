"""The same bench task with Stable-Baselines3's PPO (what the desktop app uses internally) - ~30 lines.

    python train_sb3.py                      # position task, 600k steps
    python train_sb3.py --task speed --steps 400000
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

import bench_rl_env as B
from ppo_minimal import load_cfg

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["position", "speed"])
    ap.add_argument("--steps", type=int, default=600_000)
    a = ap.parse_args()
    cfg = load_cfg(a.task)
    venv = VecMonitor(SubprocVecEnv([B.make_bench_env(cfg.to_dict(), rank=i) for i in range(8)]))
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.995, gae_lambda=0.95,
                learning_rate=3e-4, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                                                       activation_fn=nn.Tanh, log_std_init=-1.0), verbose=1)
    model.learn(a.steps)
    model.save(os.path.join(HERE, f"sb3_bench_{cfg.bench_rl.task}"))
    scale = B.StepperBenchRLEnv(cfg).obs_scale
    policy = lambda raw: model.predict(np.clip(raw * scale, -10, 10).astype(np.float32), deterministic=True)[0]
    for name, pol in (("PPO", policy), ("hand-tuned ramp", B.RampController(cfg))):
        ev = B.evaluate(pol, cfg)
        print(f"{name:16s} stalls {ev['falls']}/8  error {ev['rms_error']:.1f} {ev['error_unit']} rms  "
              f"score {ev['score']:.1f}")
