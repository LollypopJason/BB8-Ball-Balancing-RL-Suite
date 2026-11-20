"""PPO from scratch (PyTorch only) on the stepper bench - about 150 lines you can read top to bottom.

    python ppo_minimal.py                       # position task, 600k steps (~5-10 min on a laptop)
    python ppo_minimal.py --task speed --steps 400000
    python ppo_minimal.py --save-to-app         # also write best_policy.onnx where the desktop app finds it

The environment is bench_rl_env.StepperBenchRLEnv (same physics as the app: the stepper LOSES STEPS when the
speed command changes too fast for the load; a stall ends the episode). Every evaluation compares the network
with the hand-tuned RampController on the same 8 random benches.

PPO in one paragraph: run the current (random, Gaussian) policy for a while, measure how much better than
expected each action turned out (the "advantage", from a learned value function with GAE), then nudge the policy
towards the good actions - but never further than a clip range (0.2) away from the policy that collected the
data, so one batch cannot wreck it. Repeat.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]            # works inside the repo and in the exported kit

import numpy as np
import torch
import torch.nn as nn

import bench_rl_env as B
from config_and_distributions import AppConfig, default_config


class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_act, hidden=64):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, n_act))
        self.v = nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                               nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.full((n_act,), -1.0))     # exploration noise (learned)
        for m in list(self.pi) + list(self.v):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)                # start with ~zero actions
        nn.init.orthogonal_(self.v[-1].weight, 1.0)

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())


def load_cfg(task):
    p = os.path.join(HERE, "bench_config.json")                     # written by the app's export
    cfg = AppConfig.load(p) if os.path.isfile(p) else default_config()
    cfg.model_type = "stepper_bench"
    cfg.bench_rl.task = task or cfg.bench_rl.task
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=["position", "speed"])
    ap.add_argument("--steps", type=int, default=600_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--save-to-app", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.task)
    torch.manual_seed(0)
    # hyper-parameters (the same values the app uses)
    n_steps, epochs, mb, gamma, lam, clip, lr = 1024, 10, 256, 0.995, 0.95, 0.2, 3e-4
    envs = [B.StepperBenchRLEnv(cfg, seed=1000 * i) for i in range(a.envs)]
    obs = np.stack([e.reset(seed=1000 * i)[0] for i, e in enumerate(envs)])
    n_obs = obs.shape[1]
    net = ActorCritic(n_obs, 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    baseline = B.evaluate(B.RampController(cfg), cfg)
    print(f"task '{cfg.bench_rl.task}', inputs {envs[0].obs_names}. Hand-tuned ramp: stalls {baseline['falls']}/8, "
          f"error {baseline['rms_error']:.1f} {baseline['error_unit']} rms, score {baseline['score']:.1f}")
    best, done_steps, t0, ep_returns = -1e9, 0, time.time(), []
    while done_steps < a.steps:
        # ---------------- 1. collect n_steps from every env with the current policy
        O = np.zeros((n_steps, a.envs, n_obs), np.float32)
        A = np.zeros((n_steps, a.envs, 1), np.float32)
        LP, R, D, V = (np.zeros((n_steps, a.envs), np.float32) for _ in range(4))
        for t in range(n_steps):
            with torch.no_grad():
                ot = torch.as_tensor(obs)
                d = net.dist(ot)
                act = d.sample()
                LP[t] = d.log_prob(act).sum(-1).numpy()
                V[t] = net.v(ot).squeeze(-1).numpy()
            O[t], A[t] = obs, act.numpy()
            for i, e in enumerate(envs):
                o2, r, term, trunc, info = e.step(act[i].numpy())
                if trunc and not term:        # time limit, not a failure: bootstrap the value of the last state
                    with torch.no_grad():
                        r += gamma * float(net.v(torch.as_tensor(o2)[None]))
                if term or trunc:
                    ep_returns.append(info["episode_stats"]["return"])
                    o2, _ = e.reset()
                R[t, i], D[t, i] = r, float(term or trunc)
                obs[i] = o2
        done_steps += n_steps * a.envs
        # ---------------- 2. advantages with GAE(lambda)
        with torch.no_grad():
            last_v = net.v(torch.as_tensor(obs)).squeeze(-1).numpy()
        adv = np.zeros_like(R)
        gae = np.zeros(a.envs, np.float32)
        for t in reversed(range(n_steps)):
            nv = last_v if t == n_steps - 1 else V[t + 1]
            delta = R[t] + gamma * nv * (1 - D[t]) - V[t]
            gae = delta + gamma * lam * (1 - D[t]) * gae
            adv[t] = gae
        ret = adv + V
        # ---------------- 3. a few epochs of clipped policy-gradient + value regression
        bo, ba, blp = (torch.as_tensor(x.reshape(-1, *x.shape[2:])) for x in (O, A, LP))
        badv, bret = torch.as_tensor(adv.reshape(-1)), torch.as_tensor(ret.reshape(-1))
        n = len(bo)
        for _ in range(epochs):
            for idx in torch.randperm(n).split(mb):
                d = net.dist(bo[idx])
                ratio = (d.log_prob(ba[idx]).sum(-1) - blp[idx]).exp()
                ad = (badv[idx] - badv[idx].mean()) / (badv[idx].std() + 1e-8)
                pg_loss = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean()
                v_loss = ((net.v(bo[idx]).squeeze(-1) - bret[idx]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        # ---------------- 4. now and then: deterministic evaluation (mean action) against the baseline
        if done_steps % 100_000 < n_steps * a.envs:
            scale = envs[0].obs_scale

            def policy(raw_obs):
                x = torch.as_tensor(np.clip(raw_obs * scale, -10, 10), dtype=torch.float32)
                return net.pi(x).detach().numpy()
            ev = B.evaluate(policy, cfg)
            mark = ""
            if ev["score"] > best:
                best, mark = ev["score"], "  * best -> saved"
                torch.save(net.state_dict(), os.path.join(HERE, f"ppo_minimal_{cfg.bench_rl.task}.pt"))
                if a.save_to_app:
                    try:
                        save_to_app(net, cfg, ev)
                    except ImportError:
                        print("--save-to-app needs the full repository (rl_onnx_cpp_engine.py, onnx)")
            print(f"{done_steps:>9,} steps {time.time() - t0:5.0f}s  episode return {np.mean(ep_returns[-50:]):7.1f}  "
                  f"eval: stalls {ev['falls']}/8, error {ev['rms_error']:.1f} {ev['error_unit']}, "
                  f"score {ev['score']:.1f} (ramp {baseline['score']:.1f}){mark}", flush=True)


def save_to_app(net, cfg, ev):
    """Write the network as workspace/stepper_bench_rl/best_policy.onnx (the app's 'Trained network')."""
    from config_and_distributions import task_workspace
    from rl_onnx_cpp_engine import PolicySnapshot, _io_spec, _task_meta, export_onnx
    names, scale, acts = _io_spec(cfg)
    lins = [m for m in net.pi if isinstance(m, nn.Linear)]
    snap = PolicySnapshot(names, scale, [l.weight.detach().numpy().tolist() for l in lins],
                          [l.bias.detach().numpy().tolist() for l in lins], "tanh", "clip", acts, "velocity",
                          cfg.bench_rl.max_cmd_rads, cfg.robot.steps_per_rad,
                          meta={"source": "ppo_minimal.py", **_task_meta(cfg), "score": ev["score"]})
    repo_ws = os.path.join(os.path.dirname(HERE), "workspace")
    if not os.path.isabs(cfg.workspace_dir) and os.path.isdir(repo_ws):
        cfg.workspace_dir = repo_ws                                   # running inside the repository
    ws = task_workspace(cfg)
    os.makedirs(ws, exist_ok=True)
    export_onnx(snap, os.path.join(ws, "best_policy.onnx"))
    snap.save_json(os.path.join(ws, "best_policy.json"))


if __name__ == "__main__":
    main()
