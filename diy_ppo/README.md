# Bench RL kit: train your own PPO on the stepper bench

> **NL:** Alles om zelf een PPO-model voor de testbank (stepper + encoder + omniwheel) te maken: de MuJoCo
> `.xml`-modellen, de omgeving met echte stappenmotor-fysica (stappen verliezen!), een PPO van nul in ~150
> regels PyTorch en dezelfde taak met Stable-Baselines3. In de app zelf kan het ook: model *Stepper Bench* →
> tab *Stepper Bench* → **Train (PPO)**.

## What is in here

| File | What it is |
|---|---|
| `stepper_bench.xml` | The bench as a MuJoCo model: NEMA17 + omniwheel, rotor + load inertia, bearing friction, a torque-limited speed actuator `shaft_motor`, sensors `shaft_angle`, `shaft_speed`, `motor_torque`, and a green `target_marker` (mocap). Open it with `python -m mujoco.viewer --mjcf stepper_bench.xml`. |
| `validation_rig.xml`, `bb8_robot.xml` | The other two models of the app (one motor driving a test sphere; the full robot with 3 motors). |
| `bench_rl_env.py` | The gymnasium environment the app trains on (needs `stepper_bench.py` and `config_and_distributions.py` next to it). |
| `ppo_minimal.py` | PPO from scratch in plain PyTorch - read it top to bottom. |
| `train_sb3.py` | The same with Stable-Baselines3 (what the app uses). |
| `xml_env.py` | How to turn the XML alone into a gymnasium env (no app code). |
| `bench_config.json` | Your bench settings from the app (only in the exported zip; defaults are used otherwise). |

Install: `pip install mujoco gymnasium numpy torch` (+ `stable-baselines3` for `train_sb3.py`).

## The task

The network controls the **speed command** of the stepper, 100 times per second - exactly what the bench
Arduino sketch accepts (`V <rad/s>`).

* **position** (default): turn the shaft to a random target angle (up to ±3 turns; a new target every 1.5–3 s),
  as fast as possible, and stop on it. Inputs: angle error [rad], encoder speed [rad/s], last command [rad/s].
* **speed**: follow a speed reference that jumps between random values. Inputs: the reference now and 0.1 s
  ahead, encoder speed, last command.
* **Action**: `a` in [-1, 1] changes the command by `a × 40 rad/s` per 10 ms tick (limit ±60 rad/s).
* **Why it is not trivial**: a stepper is synchronous. When the command changes faster than the motor + load can
  follow, it **loses steps (stalls)** - a jump from 0 to ~30 rad/s already does that with the omniwheel at low
  supply voltage. A stall ends the episode with a large penalty. Every episode randomises the load inertia
  (×0.7–6), supply (torque ×0.65–1.05), friction, latency (0–30 ms) and encoder noise, so the network must learn
  an acceleration that works on any bench in that range, without knowing which one it has.
* **Reward per step**: `0.5·exp(-error/0.2 rad) − 0.5·error/(6π)` (position; speed uses 2 rad/s and 60 rad/s), minus a small penalty for
  changing the action.
* **Baselines** in `bench_rl_env.py`: `RampController` (hand-tuned: P-control with speed and acceleration limits)
  and `NaiveController` (goes for the goal as fast as allowed - stalls).

## Results to expect (8 random benches, same seeds for everyone)

| Controller | position task | speed task |
|---|---|---|
| Naive | stalls 8/8 | stalls 5/8 |
| Hand-tuned ramp | 0 stalls, score 67 | 0 stalls, score 95.5 |
| `ppo_minimal.py` | 0 stalls, score 74 (500k steps, ~3 min on 4 cores) | 0 stalls, score 94 (100k steps) |
| Stable-Baselines3 | 0 stalls, score 74.5 (600k steps) | 0 stalls, score 95.8 (100k steps) |

Longer training on the speed task can start trading an occasional stall on the heaviest benches for a smaller
tracking error - keep the best *evaluated* network (both scripts do), not the last one.

Score = 100 × (average fraction of the episode before a stall) − 30 × (fraction of episodes that stalled)
− 40 × (rms error / 360° for position, / 30 rad/s for speed). Higher is better.

## Run

```bash
python ppo_minimal.py                  # trains, evaluates every 100k steps against the ramp, saves the best
python ppo_minimal.py --task speed
python ppo_minimal.py --save-to-app    # also writes workspace/stepper_bench_rl/best_policy.onnx for the app
python train_sb3.py
python xml_env.py --view               # the XML-only env in MuJoCo's viewer
```

With `--save-to-app` (inside the repository) the app's Stepper Bench tab can test your network in simulation,
compare it with the baselines and **run it closed-loop on the real bench** (*Run on the real bench*).

## Ideas to try

* Change the reward (e.g. punish overshoot), the network size, `gamma`, or the action (`bench_rl.action =
  "absolute"` in the config - much harder: random exploration makes the command jump and stall).
* Add an input (e.g. the time since the target changed) - update `GoalSchedule.observe` and `obs_spec`.
* Make `xml_env.py` harder: random `model.dof_frictionloss`, rotor inertia, sensor noise, a command delay.
