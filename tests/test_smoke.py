"""Headless smoke tests: python -m pytest tests -q   (or python tests/test_smoke.py)"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_and_distributions import DP, AppConfig, default_config, create_experiment_bundle  # noqa: E402
from bb8_gym_env import BB8BalanceEnv, ValidationRigSim  # noqa: E402
from rl_onnx_cpp_engine import (PolicyRunner, build_cold_start_snapshot, ensure_initial_policy,  # noqa: E402
                                export_onnx, generate_cpp, load_onnx_snapshot, TrainingController)


def _cfg(tmp):
    c = default_config()
    c.workspace_dir = tmp
    return c


def test_distributions():
    rng = np.random.default_rng(0)
    assert DP.const(3.0).sample(rng) == 3.0
    u = [DP.uniform(1, 2).sample(rng) for _ in range(500)]
    assert 1 <= min(u) and max(u) <= 2
    n = DP.normal(0, 1, lo=-0.5, hi=0.5)
    assert all(-0.5 <= n.sample(rng) <= 0.5 for _ in range(200))
    c = default_config()
    c2 = AppConfig.from_json(c.to_json())
    assert c2.to_dict() == c.to_dict()


def test_env_modes_and_terrain():
    for omni in ("virtual", "roller"):
        c = default_config()
        c.robot.omniwheel_model = omni
        c.terrain.rough_heightfield = True
        c.disturbance.enabled = True
        c.randomization.ball.dent_depth_m = DP.uniform(0.0, 0.004)
        c.episode.target_enabled = True
        env = BB8BalanceEnv(c, seed=0)
        o, _ = env.reset(seed=1)
        assert o.shape == env.observation_space.shape
        for _ in range(50):
            o, r, term, trunc, info = env.step(env.action_space.sample())
            assert np.all(np.isfinite(o))
            if term or trunc:
                env.reset()
        env.set_target(0.5, -0.5)
        env.close()


def test_validation_rig():
    rig = ValidationRigSim()
    for _ in range(100):
        t = rig.step(10.0, 0.01)
    assert abs(t["slip_ratio"]) < 0.25, t


def test_onnx_and_cpp_roundtrip():
    tmp = tempfile.mkdtemp()
    c = _cfg(tmp)
    p = ensure_initial_policy(c)
    assert os.path.isfile(p)
    snap = build_cold_start_snapshot(c, seed=3)
    # make the outputs non-trivial
    snap.weights[-1] = (np.asarray(snap.weights[-1]) * 100).tolist()
    op = export_onnx(snap, os.path.join(tmp, "p.onnx"))
    s2 = load_onnx_snapshot(op)
    x = np.random.default_rng(0).normal(size=(5, snap.n_obs)) / np.asarray(snap.obs_scale)
    assert np.allclose(s2.forward(x), snap.forward(x), atol=1e-6)
    files = generate_cpp(snap, tmp)
    gxx = shutil.which("g++")
    if gxx:
        main = os.path.join(tmp, "main.cpp")
        with open(main, "w") as f:
            f.write('#include "bb8_policy_inference.h"\n#include <cstdio>\nint main(){float o[%d];'
                    'for(int i=0;i<%d;i++) if(scanf("%%f",&o[i])!=1) return 1; float a[%d];'
                    'bb8::policy_forward(o,a); for(int i=0;i<%d;i++) printf("%%.7f\\n",a[i]); return 0;}'
                    % (snap.n_obs, snap.n_obs, snap.n_act, snap.n_act))
        exe = os.path.join(tmp, "t")
        subprocess.check_call([gxx, "-std=c++11", "-O2", "-Wall", "-Werror", "-o", exe, main, files["cpp"]])
        out = subprocess.run([exe], input=" ".join(f"{v:.9g}" for v in x[0]), capture_output=True, text=True).stdout
        y = np.array([float(v) for v in out.split()])
        assert np.allclose(y, snap.forward(x[0]), atol=1e-5), (y, snap.forward(x[0]))
    r = PolicyRunner(onnx_path=op)
    env = BB8BalanceEnv(c)
    env.reset(seed=0)
    a = r(env._observe())
    assert a.shape == (3,)
    z = create_experiment_bundle(tmp, c, {"policy.onnx": op, "missing.csv": None})
    assert os.path.isfile(z)


def test_short_training():
    tmp = tempfile.mkdtemp()
    c = _cfg(tmp)
    c.training.n_envs = 2
    c.training.vec_env = "dummy"
    c.training.n_steps = 256
    c.training.batch_size = 128
    c.training.n_epochs = 2
    c.training.total_timesteps = 2048
    c.training.best_window_episodes = 2
    c.training.warm_start = "none"          # warm start has its own test
    c.training.eval_episodes, c.training.eval_seconds = 1, 3.0
    c.viewer.mode = "grid"
    tcn = TrainingController()
    tcn.start(c)
    msgs, t0 = [], time.time()
    while time.time() - t0 < 240:
        msgs += tcn.poll()
        if any(m["type"] == "finished" for m in msgs):
            break
        time.sleep(0.2)
    tcn.kill()
    kinds = {m["type"] for m in msgs}
    errs = [m for m in msgs if m["type"] == "error"]
    assert not errs, errs[0]["trace"]
    assert "episode" in kinds and "frames" in kinds and "checkpoint" in kinds, kinds
    assert os.path.isfile(os.path.join(tmp, "best_policy.onnx"))



def test_classical_controller_balances_and_cpp_matches():
    from classical_controller import controller_from_config, generate_controller_cpp
    c = default_config()
    c.disturbance.enabled = True
    c.episode.max_episode_s = 10
    env = BB8BalanceEnv(c, training=False)
    env.reset(seed=3)
    obs = env._observe()
    ctrl = controller_from_config(c)
    O, A = [], []
    for _ in range(env.max_steps):
        a = ctrl(obs)
        O.append(obs.copy())
        A.append(a)
        _, _, term, trunc, info = env.step(a)
        obs = info["obs_full"]
        assert not term, f"classical controller fell at t={info['time']:.2f}s"
        if trunc:
            break
    gxx = shutil.which("g++")
    if not gxx:
        return
    d = tempfile.mkdtemp()
    files = generate_controller_cpp(controller_from_config(c), d)
    main = os.path.join(d, "m.cpp")
    with open(main, "w") as f:
        f.write('#include "bb8_policy_inference.h"\n#include <cstdio>\n'
                'int main(){float o[20],a[3];bb8::reset_controller();'
                'while(true){for(int i=0;i<20;i++) if(scanf("%f",&o[i])!=1) return 0;'
                'bb8::policy_forward(o,a); printf("%.7f %.7f %.7f\\n",a[0],a[1],a[2]);}}')
    exe = os.path.join(d, "t")
    subprocess.check_call([gxx, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe, main, files["cpp"]])
    inp = "\n".join(" ".join(f"{v:.9g}" for v in o) for o in O[:400])
    out = subprocess.run([exe], input=inp, capture_output=True, text=True).stdout
    Y = np.array([[float(x) for x in line.split()] for line in out.strip().splitlines()])
    assert np.abs(Y - np.array(A[:400])).max() < 2e-3, np.abs(Y - np.array(A[:400])).max()



def test_roller_model_balances_on_50cm_ball():
    """The contact-roller omniwheel model used to chatter and fall within ~1 s at R = 0.25 m (2 ms step)."""
    from classical_controller import controller_from_config
    for seed in (1, 2):
        c = default_config()
        c.robot.omniwheel_model = "roller"
        c.disturbance.enabled = False
        c.episode.max_episode_s = 6
        assert c.robot.ball_radius_m == 0.25 and c.robot.sim_timestep_s <= 0.0005 and c.robot.frame_skip == 20
        env = BB8BalanceEnv(c, training=False)
        env.set_difficulty(1.0)
        env.reset(seed=seed)
        obs, ctrl = env._observe(), controller_from_config(c)
        for _ in range(env.max_steps):
            _, _, term, trunc, info = env.step(ctrl(obs))
            obs = info["obs_full"]
            assert not term and not env.fallen, f"roller model fell at t={info['time']:.2f}s (seed {seed})"
            if info["time"] > 1.0:
                assert info["tilt_deg"] < 6.0, info["tilt_deg"]
            if trunc:
                break
        assert abs(env.dt_ctrl - 0.01) < 1e-9


def test_warm_start_and_curriculum():
    import torch.nn as nn
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from bb8_gym_env import make_env
    from rl_onnx_cpp_engine import SB3PolicyFn, behaviour_clone, collect_teacher_dataset, evaluate_policy, snapshot_from_sb3
    c = default_config()
    venv = DummyVecEnv([make_env(c.to_dict())])
    m = PPO("MlpPolicy", venv, policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=nn.Tanh))
    data = collect_teacher_dataset(c, 30000, 0.25, workers=2)
    behaviour_clone(m, data, epochs=20, value_epochs=3)
    extra = collect_teacher_dataset(c, 8000, 0.25, workers=2, seed=5, student=snapshot_from_sb3(m, c))
    assert len(extra["X"]) >= 8000
    ev = evaluate_policy(SB3PolicyFn(m, c), c, episodes=2, difficulty=0.0, max_seconds=8)
    assert ev["falls"] == 0, ev
    env = BB8BalanceEnv(c)
    env.set_difficulty(0.0)
    env.reset(seed=1)
    assert abs(env.p["ball_mass"] - c.robot.ball_mass_kg) < 1e-9


def test_plugins():
    from plugins import discover_plugins, load_plugins
    found = {p["file"] for p in discover_plugins()}
    assert {"wind_gusts.py", "heading_hold_reward.py", "slalom_course.py", "sine_sweep_controller.py",
            "power_meter_panel.py"} <= found, found
    c = default_config()
    c.plugins.enabled = sorted(found)
    c.plugins.settings = {"wind_gusts": {"mean_force_n": 2.5}}
    reg = load_plugins(c, force=True)
    assert not reg.errors, reg.errors
    assert "Sine sweep" in reg.controllers and reg.panels and reg.rewards
    env = BB8BalanceEnv(c, training=False)
    assert "obst_cone_0" in env.xml
    env.reset(seed=0)
    assert env.target_enabled                          # slalom sets the first gate
    _, _, _, _, info = env.step(np.zeros(3))
    assert "plugin:heading_hold" in info["reward_terms"]
    assert abs(env.data.xfrc_applied[env.head_bid, 0]) > 0.5     # wind force applied
    sweep = reg.controllers["Sine sweep"].fn(c)
    assert np.asarray(sweep(np.zeros(20))).shape == (3,)



def test_jetson_package():
    import json
    import zipfile
    from deployment_package import build_jetson_package
    tmp = tempfile.mkdtemp()
    c = default_config()
    c.robot.zenith_angle_deg = 38.0
    snap = build_cold_start_snapshot(c)
    onnx_p = export_onnx(snap, os.path.join(tmp, "p.onnx"))
    z = build_jetson_package(c, tmp, onnx_p, agent_token="key123")
    names = zipfile.ZipFile(z).namelist()
    assert zipfile.ZipFile(z).read("bb8_jetson/agent_token.txt").decode().strip() == "key123"
    for need in ("bb8_jetson/jetson_agent.py", "bb8_jetson/bb8-agent.service", "bb8_jetson/robot_hw_config.json",
                 "bb8_jetson/policy/best_policy.onnx",
                 "bb8_jetson/policy/cpp/bb8_policy_inference.cpp", "bb8_jetson/classical/cpp/bb8_policy_inference.cpp",
                 "bb8_jetson/classical_controller.py", "bb8_jetson/jetson_control_loop.py", "bb8_jetson/DEPLOY.md"):
        assert need in names, need
    hw = json.loads(zipfile.ZipFile(z).read("bb8_jetson/robot_hw_config.json"))
    assert hw["zenith_angle_deg"] == 38.0 and hw["ball_radius_m"] == c.robot.ball_radius_m
    assert hw["tmc_uart_ports"]            # wiring fields preserved
    # the robot-side scripts must stay importable on JetPack 4 (Python 3.6): no postponed annotations etc.
    import ast
    for fn in ("jetson_agent.py", "jetson_control_loop.py"):
        src = zipfile.ZipFile(z).read("bb8_jetson/" + fn).decode()
        assert "from __future__ import annotations" not in src, fn
        assert not any(isinstance(n, ast.NamedExpr) for n in ast.walk(ast.parse(src))), fn


def test_verification_examples():
    import verification_examples as V
    c = default_config()
    for ex in V.CATALOG:
        pred = ex.predict(c)
        assert all(k in pred for k in (f.key for f in ex.fields)), ex.key
    rows = V.compare(V.BY_KEY["spin_in_place"], {"head_yaw_rate_rads": -2.0},
                     V.BY_KEY["spin_in_place"].predict(c))
    assert rows[0]["ok"] is False                       # wrong sign must fail
    changes = V.BY_KEY["imu_noise"].apply(c, {"gyro_std_rads": 0.02})
    assert changes and abs(c.randomization.imu.gyro_noise_std_rads.high - 0.04) < 1e-9



def test_stepper_bench_model():
    import stepper_bench as SB
    c = default_config()
    c.bench.profile, c.bench.amplitude_rads = "staircase", 20.0
    a = SB.analyze(SB.simulate(c), c)
    assert abs(a["speed_ratio"] - 1.0) < 0.01 and not a["lost_sync"], a
    assert abs(a["turns_measured"] - a["turns_commanded"]) < 0.01
    c.bench.profile, c.bench.amplitude_rads, c.bench.duration_s = "ramp", 120.0, 8.0
    a = SB.analyze(SB.simulate(c), c)
    assert a["lost_sync"] and 60 < a["stall_speed_rads"] < 100, a     # pull-out beyond max speed
    # CSV round trip + latency identification (the simulator's own estimator lag is subtracted)
    c = default_config()
    c.bench.profile, c.bench.latency_s = "step", 0.03
    p = SB.save_trace_csv(SB.simulate(c, seed=2), os.path.join(tempfile.mkdtemp(), "b.csv"))
    c2 = default_config()
    c2.bench.profile = "step"
    real = SB.load_trace_csv(p, c2)
    ident = SB.identify(SB.analyze(real, c2), c2, real)
    assert abs(ident["latency_s"] - 0.03) < 0.011, ident
    changes = SB.apply_identified(c2, ident)
    assert abs(c2.bench.latency_s - ident["latency_s"]) < 1e-9 and changes
    # 3D bench model: every mount / rotation compiles and rests on the cutting mat (top at z = 2 mm)
    import mujoco
    for mount, rot, load in (("bracket", (0, 0, 0), "omniwheel"), ("on_back", (0, 0, 0), "disc"),
                             ("free", (35, -20, 70), "none"), ("on_back", (180, 0, 0), "omniwheel")):
        c = default_config()
        c.bench.mount, c.bench.load = mount, load
        c.bench.rotate_x_deg, c.bench.rotate_y_deg, c.bench.rotate_z_deg = rot
        sim = SB.StepperBenchSim(c)
        lowest = np.inf
        for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            sim.set_angle(ang)
            for gid in range(2, sim.model.ngeom):
                if sim.model.geom(gid).name == "target_marker_geom":
                    continue
                ctr, h = sim.model.geom_aabb[gid, :3], sim.model.geom_aabb[gid, 3:]
                R = sim.data.geom_xmat[gid].reshape(3, 3)
                lowest = min(lowest, (sim.data.geom_xpos[gid] + R @ ctr)[2] - np.abs(R @ np.diag(h)).sum(1)[2])
        assert abs(lowest - 0.002) < 2e-5, (mount, rot, lowest)
        assert sim.view_center[2] > 0.002 and 0.05 < sim.view_size < 0.3
        assert mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "bracket_base") >= 0 or mount != "bracket"


def test_bench_serial_with_fake_arduino():
    import stepper_bench as SB
    d = tempfile.mkdtemp()
    pf = os.path.join(d, "port")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.Popen([sys.executable, os.path.join(root, "tools", "fake_bench_arduino.py"), "--fast",
                             "--real-microsteps", "8", "--port-file", pf], stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if os.path.exists(pf) and open(pf).read().strip():
                break
            time.sleep(0.1)
        c = default_config()
        c.bench.profile, c.bench.amplitude_rads = "staircase", 8.0
        link = SB.BenchSerial(open(pf).read().strip())
        link.run_profile(c.bench)
        t0 = time.time()
        while not link.ended and time.time() - t0 < 20:
            time.sleep(0.05)
        assert link.ended and len(link.samples) == 600
        a = SB.analyze(SB.trace_from_samples(link.samples, c), c)
        assert abs(a["speed_ratio"] - 2.0) < 0.05, a          # 1/8 driver vs 1/16 assumed -> twice as fast
        assert "max_speed_rads" not in SB.identify(a, c)        # a ratio error is not misread as a stall
        link.close()
    finally:
        proc.terminate()


def test_friendly_errors():
    import errno
    import friendly_errors as F
    cases = [(PermissionError(13, "could not open port 'COM3': PermissionError(13, 'Access is denied.')"),
              "Serial port is busy"),
             (Exception("could not open port /dev/ttyUSB0: [Errno 2] No such file or directory"), "Serial port not found"),
             (TimeoutError("COM5: no answer from the bench sketch"), "Arduino is not answering"),
             (ConnectionRefusedError(111, "Connection refused"), "The robot agent is not running"),
             (OSError(errno.EHOSTUNREACH, "No route to host"), "Cannot reach the robot"),
             (ValueError("XML Error: unrecognized attribute 'sizee'\nElement 'geom', line 12"),
              "Robot model file is invalid"),
             (MemoryError(), "Out of memory"), (OSError(errno.ENOSPC, "No space left on device"), "Disk is full"),
             (ModuleNotFoundError("No module named 'serial'"), "A Python package is missing"),
             ("Traceback (most recent call last):\n  x\nRuntimeError: INVALID_ARGUMENT : Got invalid dimensions",
              "Policy does not fit this robot"),
             (RuntimeError("something odd"), "Something went wrong")]
    for err, title in cases:
        f = F.explain(err, "testing")
        assert f.title == title, (err, f.title)
        assert f.message and f.details
    assert F.explain(MemoryError()).hints


def test_arduino_tools():
    import json as _json
    import arduino_tools as AT
    AT.list_serial_ports()                                  # must not raise without hardware
    cmds = AT.upload_commands("cli", "COM3", "arduino:avr:nano:cpu=atmega328old", "sk")
    assert cmds[1] == ["cli", "core", "install", "arduino:avr"] and cmds[2][:2] == ["cli", "compile"]
    assert "--upload" in cmds[2] and cmds[2][-1] == "sk"
    assert AT.cli_download_url().startswith("https://downloads.arduino.cc/arduino-cli/")
    # fake arduino-cli: board detection from its JSON (1.x format)
    d = tempfile.mkdtemp()
    cli = os.path.join(d, "fake_cli.py")
    with open(cli, "w") as f:
        f.write("import json,sys\nprint(json.dumps({'detected_ports':[{'matching_boards':[{'name':'Arduino Uno',"
                "'fqbn':'arduino:avr:uno'}],'port':{'address':'/dev/ttyACM7','label':'/dev/ttyACM7'}}]}))\n")
    sh = os.path.join(d, "arduino-cli")
    with open(sh, "w") as f:
        f.write(f"#!/bin/sh\nexec {sys.executable} {cli} \"$@\"\n")
    os.chmod(sh, 0o755)
    if os.name != "nt":
        assert AT.detect_board(sh, "/dev/ttyACM7") == {"name": "Arduino Uno", "fqbn": "arduino:avr:uno"}
        assert AT.detect_board(sh, "/dev/ttyACM9") == {}
    tried = []

    def conn(dev):
        tried.append(dev)
        if dev != "B":
            raise TimeoutError("no answer")
        return "link"
    assert AT.auto_connect(conn, ports=["A", "B", "C"], log=lambda *_: None) == ("B", "link") and tried == ["A", "B"]


def test_robot_agent_with_simulated_robot():
    """jetson_agent.py + jetson_control_loop.py --sil, driven through robot_link like the GUI does."""
    import base64
    import json as _json
    import robot_link as RL
    c = default_config()
    sim = RL.start_simulated_robot(c)
    try:
        try:
            RL.RobotLink.connect(sim["host"], sim["port"], "wrong-key")
            raise AssertionError("bad token accepted")
        except RL.AgentError as e:
            assert "bad token" in str(e)
        link = RL.RobotLink.connect(sim["host"], sim["port"], sim["token"])
        try:
            RL.RobotLink.connect(sim["host"], sim["port"], sim["token"])
            raise AssertionError("second client accepted")
        except RL.AgentError as e:
            assert "busy" in str(e)
        assert link.hello["sim_only"] and not link.hello["running"]
        assert "zenith_angle_deg" in link.update_config({"zenith_angle_deg": 33.0, "i2c_bus": 7})["changed"]
        assert link.upload_bytes("policy/x.json", b"{}")["size"] == 2
        for bad in ("../evil.json", "/etc/x.json", "policy/run.sh"):
            try:
                link.upload_bytes(bad, b"x")
                raise AssertionError(bad)
            except RL.AgentError:
                pass
        link.start(controller="classical", seconds=2)
        tel, ex = [], None
        t0 = time.time()
        while ex is None and time.time() - t0 < 30:
            for e in link.drain():
                tel += [e] if e["type"] == "tel" else []
                ex = e if e["type"] == "exit" else ex
            time.sleep(0.02)
        assert ex and ex["code"] == 0 and len(tel) > 20, (ex, len(tel))
        assert max(t["tilt_deg"] for t in tel) < 6 and "odo" in tel[-1] and "truth" in tel[-1]
        link.start(test="fall-time", seconds=1.5)              # interactive prompt answered by the "app"
        prompts, ex = 0, None
        t0 = time.time()
        while ex is None and time.time() - t0 < 30:
            for e in link.drain():
                if e["type"] == "prompt":
                    prompts += 1
                    link.answer("")
                ex = e if e["type"] == "exit" else ex
            time.sleep(0.02)
        assert prompts == 1 and ex["code"] == 0 and ex["results"]
        res = _json.loads(base64.b64decode(ex["results"][0]["data"]))
        assert res["test"] == "fall-time" and "time_5_to_25deg_s" in res["measured"]
        link.start(controller="classical")                     # E-STOP during an endless run
        time.sleep(1.0)
        link.estop()
        assert not link.status()["running"]
        link.start(controller="classical")                     # app disconnects -> agent stops the run
        time.sleep(0.5)
        link.close()
        time.sleep(3.0)
        link2 = RL.RobotLink.connect(sim["host"], sim["port"], sim["token"])
        assert not link2.status()["running"]
        link2.close()
    finally:
        RL.stop_simulated_robot(sim)


def test_bench_rl_env_and_baselines():
    import math
    import bench_rl_env as B
    for task in ("position", "speed"):
        c = default_config()
        c.model_type, c.bench_rl.task = "stepper_bench", task
        env = B.StepperBenchRLEnv(c, seed=3)
        o, info = env.reset(seed=3)
        assert o.shape == env.observation_space.shape == (len(B.obs_spec(c)[0]),)
        assert np.allclose(o, np.clip(info["obs_full"] * env.obs_scale, -10, 10))
        tot = 0
        for _ in range(env.max_steps):
            o, r, term, trunc, info = env.step(np.zeros(1))      # motor held: no stall, no run-away
            tot += r
            if term or trunc:
                break
        assert trunc and "episode_stats" in info and np.isfinite(tot)
        assert env.get_render_state()["qpos"].shape == (1,)
        naive = B.evaluate(B.NaiveController(c), c, episodes=4)
        ramp = B.evaluate(B.RampController(c), c, episodes=4)
        assert ramp["falls"] == 0 and naive["falls"] >= 2 and ramp["score"] > naive["score"], (task, naive, ramp)
    # the delta action: |a| = 1 changes the command by max_step_rads per tick, capped at max_cmd_rads
    assert B.command_from_action(c, 1.0, 50.0) == c.bench_rl.max_cmd_rads
    assert abs(B.command_from_action(c, -0.5, 10.0) - (10.0 - 0.5 * c.bench_rl.max_step_rads)) < 1e-9
    assert abs(B.action_from_command(c, 30.0, 10.0) - 20.0 / c.bench_rl.max_step_rads) < 1e-9
    # green target marker sits on the wheel at the target angle
    c.bench_rl.task = "position"
    env = B.StepperBenchRLEnv(c)
    p0, p1 = env.target_marker_pos(0.0), env.target_marker_pos(math.pi)
    assert np.linalg.norm(p0 - p1) > 0.01 and p0[2] > 0


def test_bench_rl_training_and_kit():
    """PPO training of the bench through the app's training worker; results stay out of the robot's workspace."""
    import zipfile
    import bench_rl_env as B
    import mujoco
    c = default_config()
    c.model_type = "stepper_bench"
    c.workspace_dir = tempfile.mkdtemp()
    t = c.training
    t.n_envs, t.vec_env, t.n_steps, t.batch_size, t.n_epochs = 2, "subproc", 512, 256, 3
    t.total_timesteps, t.eval_every_steps, t.eval_episodes = 8192, 4096, 2
    tcn = TrainingController()
    tcn.start(c)
    msgs, t0 = [], time.time()
    while time.time() - t0 < 240:
        msgs += tcn.poll()
        if not tcn.running and time.time() - t0 > 3:
            break
        time.sleep(0.2)
    msgs += tcn.poll()
    assert not [m for m in msgs if m["type"] == "error"], [m["trace"] for m in msgs if m["type"] == "error"]
    evals = [m for m in msgs if m["type"] == "eval"]
    assert evals and all("error_unit" in m for m in evals)
    # trained from scratch: the evaluation before any training is only a baseline, never the saved model
    assert evals[0]["timesteps"] == 0 and evals[0].get("baseline") and not evals[0]["improved"]
    bests = [m for m in msgs if m["type"] == "best"]
    assert bests and all(m["timesteps"] > 0 for m in bests), [m["timesteps"] for m in bests]
    ws = os.path.join(c.workspace_dir, "stepper_bench_rl")
    best = os.path.join(ws, "best_policy.onnx")
    assert os.path.isfile(best) and not os.path.isfile(os.path.join(c.workspace_dir, "best_policy.onnx"))
    runner = PolicyRunner(onnx_path=best)
    assert runner.snap.obs_names == B.obs_spec(c)[0] and runner.snap.meta["bench_action"] == "delta"
    ev = B.evaluate(runner, c, episodes=2)
    assert np.isfinite(ev["score"])
    # do-it-yourself kit: XML models + env + scripts; the bench XML is a working motor model
    z = B.build_diy_kit(c, c.workspace_dir)
    names = zipfile.ZipFile(z).namelist()
    for f in ("stepper_bench.xml", "validation_rig.xml", "bb8_robot.xml", "bench_rl_env.py", "stepper_bench.py",
              "config_and_distributions.py", "ppo_minimal.py", "train_sb3.py", "xml_env.py", "README.md",
              "bench_config.json"):
        assert "bench_rl_kit/" + f in names, f
    m = mujoco.MjModel.from_xml_string(zipfile.ZipFile(z).read("bench_rl_kit/stepper_bench.xml").decode())
    d = mujoco.MjData(m)
    d.ctrl[0] = 20.0
    for _ in range(200):
        mujoco.mj_step(m, d)
    assert abs(d.sensor("shaft_speed").data[0] - 20.0) < 1.0 and m.nmocap == 1


def test_bench_policy_on_virtual_hardware():
    """Closed loop PC <-> (virtual) Arduino: encoder samples -> controller -> 'V' commands."""
    import bench_rl_env as B
    import stepper_bench as SB
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pf = os.path.join(tempfile.mkdtemp(), "port")
    proc = subprocess.Popen([sys.executable, os.path.join(root, "tools", "fake_bench_arduino.py"), "--port-file", pf],
                            stdout=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while not (os.path.exists(pf) and open(pf).read().strip()) and time.time() - t0 < 20:
            time.sleep(0.1)
        c = default_config()
        link = SB.BenchSerial(open(pf).read().strip())
        run = B.HardwarePolicyRun(link, B.RampController(c), c, seconds=4.0, seed=2)
        run.start()
        t0 = time.time()
        while run.running and time.time() - t0 < 30:
            time.sleep(0.05)
        link.close()
        assert not run.error_text and run.sign == 1.0, run.error_text
        a = np.array(run.trace)
        assert a[-1, 0] > 3.5
        change = np.nonzero(np.diff(a[:, 1]))[0]                 # last sample before each new target + the end
        before = np.concatenate([change, [len(a) - 1]])
        assert a[before, 5].min() < 5.0, a[before]                 # the shaft reached a target within 5 deg
    finally:
        proc.terminate()


def test_bench_policy_c_export_and_jetson_runner():
    """Trained-bench network as C (matches Python) + the JETGPIO runner built against a mock that simulates the
    stepper and the AS5600 (I2C-free 'sim' encoder and the real PWM decoding through the edge callback)."""
    import csv as _csv
    import bench_c_export as BX
    import bench_rl_env as B
    gcc = shutil.which("gcc")
    if not gcc:
        print("gcc not found - skipped")
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = tempfile.mkdtemp()
    c = default_config()
    c.model_type = "stepper_bench"
    snap = build_cold_start_snapshot(c, seed=5)
    rng = np.random.default_rng(0)
    snap.weights = [(np.asarray(W) + rng.normal(0, 0.3, np.shape(W))).tolist() for W in snap.weights]
    out = BX.build_jetson_bench_c(snap, BX.cfg_for_snapshot(snap, c), d)
    main = os.path.join(out, "m.c")
    with open(main, "w") as f:
        f.write('#include "bench_policy.h"\n#include <stdio.h>\nint main(void){float o[BENCH_POLICY_N_OBS];int i;'
                'for(;;){for(i=0;i<BENCH_POLICY_N_OBS;i++) if(scanf("%f",&o[i])!=1) return 0;'
                'float a=bench_policy_forward(o); printf("%.7f %.7f\\n",a,bench_policy_command(a,o[2]));}}')
    subprocess.check_call([gcc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", "-o", os.path.join(out, "t"), main,
                           os.path.join(out, "bench_policy.c"), "-lm"])
    O = rng.normal(0, 1, (200, 3)) * np.array([5.0, 20.0, 30.0])
    res = subprocess.run([os.path.join(out, "t")], input="\n".join(" ".join(f"{v:.6f}" for v in o) for o in O),
                         capture_output=True, text=True).stdout
    Y = np.array([[float(x) for x in ln.split()] for ln in res.strip().splitlines()])
    ref = snap.forward(O.astype(np.float32)).reshape(-1)
    assert np.abs(Y[:, 0] - ref).max() < 1e-5
    assert np.abs(Y[:, 1] - [B.command_from_action(c, a, o[2]) for a, o in zip(ref, O)]).max() < 1e-3
    # the runner, against the JETGPIO mock (simulated TMC2208 + stepper on your pins, AS5600 angle from it)
    mock = os.path.join(root, "tests", "jetgpio_mock")
    exe = os.path.join(out, "runner")
    subprocess.check_call([gcc, "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-DBENCH_SIM", "-I", mock,
                           "-o", exe, os.path.join(out, "bench_policy_runner.c"), os.path.join(out, "bench_policy.c"),
                           os.path.join(mock, "jetgpio_mock.c"), "-lpthread", "-lm"])
    r = subprocess.run([exe, "--mode", "test-encoder", "--seconds", "0.2"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "magnet ok" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([exe, "--mode", "test-motor"], capture_output=True, text=True, timeout=60)
    ratios = [float(ln.split("ratio ")[1]) for ln in r.stdout.splitlines() if "-> ratio " in ln]
    assert r.returncode == 0 and len(ratios) == 4 and all(0.85 < x < 1.1 for x in ratios), r.stdout + r.stderr
    log = os.path.join(out, "run.csv")
    r = subprocess.run([exe, "--controller", "ramp", "--targets", "1.5,-1", "--hold", "2.5", "--seconds", "4.9",
                        "--log", log], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = list(_csv.DictReader(open(log)))
    at = lambda tt: min(rows, key=lambda row: abs(float(row["t_s"]) - tt))
    for tt, goal in ((2.4, 1.5), (4.85, -1.0)):               # the shaft reached each target before it changed
        assert abs(float(at(tt)["enc_pos_rad"]) / (2 * np.pi) - goal) < 0.03, (tt, at(tt))
    trace = SB_load(log, c)
    assert len(trace["t"]) > 400
    # a weaker motor (the mock loses steps above 25 rad/s): test-limits finds its limit, the caps hold
    weak = dict(os.environ, JETGPIO_MOCK_MAX_RADS="25")
    r = subprocess.run([exe, "--mode", "test-limits"], capture_output=True, text=True, timeout=240, env=weak)
    assert r.returncode == 0 and "Safe: up to 16 rad/s" in r.stdout and "--max-speed 16" in r.stdout, r.stdout + r.stderr
    # (the mock motor only caps the speed, it cannot lose synchronisation like a real one: check the capped run)
    log2 = os.path.join(out, "capped.csv")
    r = subprocess.run([exe, "--controller", "ramp", "--targets", "2,-2", "--hold", "2", "--seconds", "4",
                        "--max-speed", "16", "--max-accel", "2400", "--log", log2],
                       capture_output=True, text=True, timeout=60, env=weak)
    assert "STALL" not in r.stderr and "finished after 4.0 s" in r.stdout, r.stdout + r.stderr
    cmds = [abs(float(row["cmd_rads"])) for row in _csv.DictReader(open(log2))]
    assert max(cmds) <= 16.0 + 1e-6, max(cmds)
    # a safety stop ends the program with exit code 1 (here: the stall guard on a motor stuck at 8 rad/s)
    r = subprocess.run([exe, "--controller", "ramp", "--targets", "3", "--seconds", "3"], capture_output=True,
                       text=True, timeout=60, env=dict(os.environ, JETGPIO_MOCK_MAX_RADS="8"))
    assert r.returncode == 1 and "STALL" in r.stderr, (r.returncode, r.stdout + r.stderr)


def SB_load(path, cfg):
    import stepper_bench as SB
    return SB.load_trace_csv(path, cfg)                        # the runner's log imports into the app


def test_parameter_uncertainty():
    """'Every value +-%': perturbed copies, per-episode application, live change, GUI env unaffected."""
    from config_and_distributions import geometry_key, perturb_config
    c = default_config()
    p = perturb_config(c, 5.0, np.random.default_rng(1))
    rc0, rc1 = c.robot, p.robot
    for k in ("ball_radius_m", "zenith_angle_deg", "head_mass_kg", "ball_mass_kg", "head_cog_height_m",
              "stepper_holding_torque_nm"):
        a, b = getattr(rc0, k), getattr(rc1, k)
        assert a != b and abs(b / a - 1) <= 0.05 + 1e-9, k
    assert abs(rc1.head_cog_offset_x_m) <= 0.05 * 0.15 + 1e-12 and rc1.head_cog_offset_x_m != 0
    assert all(abs(x - y) <= 1.0 + 1e-9 for x, y in zip(rc1.wheel_azimuths_deg, rc0.wheel_azimuths_deg))
    lo0, lo1 = c.randomization.ball.sliding_grip.low, p.randomization.ball.sliding_grip.low
    assert lo0 != lo1 and abs(lo1 / lo0 - 1) <= 0.05 + 1e-9
    assert c.robot.control_hz == p.robot.control_hz and c.robot.physics_timestep_s == p.robot.physics_timestep_s
    q = perturb_config(c, 5.0, np.random.default_rng(1), include_geometry=False)
    assert geometry_key(q.robot) == geometry_key(c.robot) and q.robot.stepper_kv != c.robot.stepper_kv
    assert q.robot.ball_mass_kg != c.robot.ball_mass_kg          # masses are shifted without a rebuild
    assert perturb_config(c, 0.0, np.random.default_rng(1)) is c
    # in the env: every episode perturbed at fraction 1, none at 0, rebuilds only for geometry
    c.uncertainty.percent, c.uncertainty.episode_fraction = 5.0, 1.0
    env = BB8BalanceEnv(c, seed=3, training=True)
    zen = []
    for sd in range(4):
        env.reset(seed=sd)
        zen.append(env.cfg.robot.zenith_angle_deg)
        assert env.perturbed
    assert len(set(zen)) == 4 and all(abs(z / 31.0 - 1) <= 0.05 for z in zen)
    env.set_uncertainty(0.0)                                   # live change
    env.reset(seed=9)
    assert not env.perturbed and env.cfg.robot.zenith_angle_deg == 31.0
    for _ in range(50):
        env.step(np.zeros(3))
    gui_env = BB8BalanceEnv(c, seed=3, training=False)          # the GUI viewport stays on your numbers
    gui_env.reset(seed=1)
    assert not gui_env.perturbed


def test_ground_slope_and_realism_sources():
    import mujoco
    from config_and_distributions import DP, apply_robustness_preset
    # sloped floor together with rough ground: every surface tilts, the ball starts on it, never inside it
    c = apply_robustness_preset(default_config(), "real_world")
    c.terrain.ground_tilt_deg = DP.const(5.0, "deg", 0, 20)
    c.disturbance.enabled = False
    env = BB8BalanceEnv(c, training=False)
    env.set_difficulty(1.0)
    env.reset(seed=2)
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    assert all(d.contact[i].dist > -1e-4 for i in range(d.ncon)), "ball starts inside the ground"
    hf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground_hfield")
    assert hf in env.tilt_gids and abs(m.geom_quat[hf][0] - np.cos(np.radians(5) / 2)) < 1e-6
    for _ in range(30):
        env.step(np.zeros(3))
    touching = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[i].geom1) for i in range(d.ncon)}
    assert "ground_hfield" in touching and np.linalg.norm(env.ball_pos()[:2]) > 0.002     # rolls on the slope
    # IMU mounting tilt -> constant attitude offset; stale samples repeat; loop jitter changes physics steps
    c = default_config()
    for k in c.randomization.imu.__dataclass_fields__:
        if k.endswith("_std_rad") or k.endswith("_std_rads") or k.endswith("_std_ms2"):
            setattr(c.randomization.imu, k, DP.const(0.0, "", 0, 1))
    c.randomization.imu.mount_tilt_deg = DP.const(2.0, "deg", 0, 10)
    c.disturbance.enabled = False
    env = BB8BalanceEnv(c, training=False)
    env.reset(seed=4)
    off = np.degrees(np.linalg.norm(env.p["imu_mount"][:2]))
    assert abs(off - 2.0) < 1e-6 and np.allclose(env.imu_bias[0:2], env.p["imu_mount"][:2])
    c.randomization.imu.mount_tilt_deg = DP.const(0.0, "deg", 0, 10)
    c.randomization.imu.dropout_prob = DP.const(0.5, "prob", 0, 0.5)
    env = BB8BalanceEnv(c, training=False)
    env.reset(seed=5)
    same = 0
    prev = env._observe()[:3]
    for _ in range(200):
        _, _, _, _, info = env.step(np.array([0.3, -0.2, 0.1]))
        cur = info["obs_full"][:3]
        same += int(np.array_equal(cur, prev))
        prev = cur
    assert 60 < same < 140, same                     # ~half of the samples are stale
    c.randomization.imu.dropout_prob = DP.const(0.0, "prob", 0, 0.5)
    c.randomization.actuators.loop_jitter_prob = DP.const(0.5, "prob", 0, 0.5)
    env = BB8BalanceEnv(c, training=False)
    env.reset(seed=6)
    t0 = env.data.time
    for _ in range(200):
        env.step(np.zeros(3))
    dt = env.data.time - t0
    assert abs(dt - 200 * env.dt_ctrl) > 1e-9 and abs(dt - 200 * env.dt_ctrl) < 0.2 * 200 * env.dt_ctrl


def test_head_shape_options():
    import mujoco
    from mjcf_generator import build_xml
    from bb8_gym_env import BB8BalanceEnv as Env
    c = default_config()
    base = Env(c, training=False)
    hb = mujoco.mj_name2id(base.model, mujoco.mjtObj.mjOBJ_BODY, "head")
    gid = lambda e, n: mujoco.mj_name2id(e.model, mujoco.mjtObj.mjOBJ_GEOM, n)

    def dome_height(e):     # MuJoCo re-centres + rotates meshes onto principal axes: height = smallest extent
        mid = e.model.geom_dataid[gid(e, "head_dome")]
        a, n = e.model.mesh_vertadr[mid], e.model.mesh_vertnum[mid]
        v = e.model.mesh_vert[a:a + n]
        return float(np.min(v.max(0) - v.min(0)))
    c2 = default_config()
    c2.robot.head_collar_height_m, c2.robot.head_clearance_m, c2.robot.head_dome_height_m = 0.08, 0.02, 0.15
    c2.robot.head_inertia_kgm2 = [0.03, 0.03, 0.04]
    e2 = Env(c2, training=False)
    collar0 = 0.24 * c.robot.head_radius_m
    plate = lambda e: e.model.geom_pos[gid(e, "head_plate")][2]
    assert abs(plate(e2) - plate(base) - 0.02) < 1e-6                                  # extra gap
    assert abs(e2.model.geom_size[gid(e2, "head_collar")][1] - 0.04) < 1e-6            # collar half height
    assert abs(base.model.geom_size[gid(base, "head_collar")][1] - collar0 / 2) < 1e-6
    assert abs(dome_height(e2) - 0.15) < 2e-3 and abs(dome_height(base) - 0.66 * 0.15) < 2e-3
    nom = e2.nom_head_inertia
    assert np.allclose(nom, [0.03, 0.03, 0.04], rtol=1e-3), nom
    assert not np.allclose(base.model.body_inertia[hb], [0.03, 0.03, 0.04])
    c2.robot.head_inertia_kgm2 = [0.01, 0.01, 0.05]             # impossible inertia -> clear error
    try:
        build_xml(c2, base.structural)
        raise AssertionError("impossible inertia accepted")
    except ValueError as e:
        assert "not physically possible" in str(e)


def test_jetson_cpp_runner_compiles_and_stops_on_bad_sensors():
    gxx = shutil.which("g++")
    if not gxx:
        print("g++ not found - skipped")
        return
    from classical_controller import controller_from_config, generate_controller_cpp
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = tempfile.mkdtemp()
    c = default_config()
    generate_cpp(build_cold_start_snapshot(c), os.path.join(d, "rl"))
    generate_controller_cpp(controller_from_config(c), os.path.join(d, "classical"))
    for v in ("rl", "classical"):
        src = os.path.join(d, v, "bb8_policy_inference.cpp")
        subprocess.check_call([gxx, "-std=c++14", "-O1", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(d, v),
                               "-o", os.path.join(d, "runner_" + v), os.path.join(root, "deployment_jetson",
                                                                                   "jetson_control_loop.cpp"),
                               src, "-lpthread"])
        main = os.path.join(d, v, "nan.cpp")
        with open(main, "w") as f:
            f.write('#include "bb8_policy_inference.h"\n#include <cmath>\n#include <cstdio>\nint main(){'
                    'float s[3], w[3]; float x = 0.01f;'
                    'bool ok = bb8::compute_stepper_commands(x,x,0,0,0,0,0,0,9.81f,0,0,0,0,0,0,0,0,0,0,0,'
                    '&s[0],&s[1],&s[2],&w[0],&w[1],&w[2]);'
                    'bool bad = bb8::compute_stepper_commands(NAN,x,0,0,0,0,0,0,9.81f,0,0,0,0,0,0,0,0,0,0,0,'
                    '&s[0],&s[1],&s[2],&w[0],&w[1],&w[2]);'
                    'printf("%d %d %g %g %g\\n", ok, bad, s[0], s[1], s[2]); return 0;}')
        exe = os.path.join(d, v, "nan")
        subprocess.check_call([gxx, "-std=c++14", "-Wall", "-I", os.path.join(d, v), "-o", exe, main, src])
        out = subprocess.run([exe], capture_output=True, text=True).stdout.split()
        assert out[:2] == ["1", "0"] and all(float(x) == 0.0 for x in out[2:]), (v, out)


def test_cpp_implementation_guide():
    """Guide + example program for several policy shapes; the example must compile and run against the export."""
    from cpp_guide import guide_markdown, io_rows, write_cpp_guide
    gxx = shutil.which("g++")
    for variant in ("default", "masked", "torque"):
        c = default_config()
        if variant == "masked":
            c.network.obs_mask.update({"enc_pos": True, "target_err": False})
            c.network.action_mask = [True, False, True]
        if variant == "torque":
            c.network.action_mode = "torque"
        snap = build_cold_start_snapshot(c)
        d = tempfile.mkdtemp()
        files = generate_cpp(snap, d)
        files.update(write_cpp_guide(snap, d, c))
        md = open(files["guide"], encoding="utf-8").read()
        used = [r["name"] for r in io_rows(snap) if r["used"]]
        assert used == snap.obs_names
        assert f"reads the **{len(used)}** marked" in md and "## Inputs" in md and "## Outputs" in md
        for line in md.splitlines():                       # no broken Markdown table rows
            if line.startswith("| ") and "---" not in line:
                assert line.count("|") in (3, 8), line
        if variant == "masked":
            assert "leave them 0" in md and "Masked outputs (motor2)" in md
        if variant == "torque":
            assert "torque_nm[3]" in md and "step_rate[3]" not in md
        svg = open(files["diagram"], encoding="utf-8").read()
        assert svg.startswith("<svg") and svg.count("<text") > 40
        if gxx:
            exe = os.path.join(d, "loop")
            subprocess.check_call([gxx, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe,
                                   files["example"], files["cpp"]])
            r = subprocess.run([exe, "120"], capture_output=True, text=True, timeout=30)
            assert r.returncode == 0 and "norm =" in r.stdout, (variant, r.returncode, r.stderr)
    assert "stepper-bench policy" in guide_markdown(type(snap)(["x"], [1.0], snap.weights, snap.biases))


def test_start_window_session_scan():
    import json
    from start_window import read_training_session, rename_session, scan_sessions
    ws = tempfile.mkdtemp()

    def mk(folder, steps, total, bench=False):
        c = default_config()
        c.training.total_timesteps = total
        if bench:
            c.model_type = "stepper_bench"
        d = os.path.join(ws, *(("stepper_bench_rl",) if bench else ()), "sessions", folder)
        os.makedirs(d)
        c.save(os.path.join(d, "config.json"))
        with open(os.path.join(d, "training_progress.csv"), "w") as f:
            f.write("timesteps,wall_s,episode_return,survival_s,mean_tilt_deg,max_tilt_deg,final_target_dist,"
                    "fallen,missed_steps,difficulty\n")
            for i in range(100):
                f.write(f"{(i + 1) * steps // 100},{i},1,{10 + i * 0.1:.1f},1,2,0.1,{int(i % 4 == 0)},0,1\n")
        open(os.path.join(d, "latest_model.zip"), "w").close()
        return d
    a = mk("session_20261201_160000", 1_500_000, 3_000_000)
    mk("session_20261130_090000", 3_000_000, 3_000_000)
    mk("session_20261129_120000", 400_000, 400_000, bench=True)
    os.makedirs(os.path.join(ws, "sessions", "not_a_session"))          # ignored: no config.json
    os.makedirs(os.path.join(ws, "wizard_sessions"))
    json.dump({"name": "Outdoor", "completed_steps": [0, 1]}, open(os.path.join(ws, "wizard_sessions",
                                                                               "o.bb8wizard.json"), "w"))
    preset = os.path.join(ws, "p.json")
    default_config().save(preset)
    items = scan_sessions(ws, presets=[preset, os.path.join(ws, "missing.json")])
    kinds = sorted(i.kind for i in items)
    assert kinds == ["bench_session", "preset", "session", "session", "wizard"], kinds
    s = read_training_session(a)
    assert s.name == "Session 1 Dec 2026, 16:00" and s.steps == 1_500_000 and s.status == "stopped at 50 %"
    assert s.episodes == 100 and abs(s.recent_survival_s - (10 + 0.1 * 69.5)) < 0.01 and s.recent_falls_pct == 25.0
    assert s.has_latest and not s.has_best and "BB-8" in s.model
    assert [i.status for i in items if i.kind == "bench_session"] == ["finished"]
    rename_session(s, "Slope test")
    assert read_training_session(a).name == "Slope test"


def test_observation_memory():
    """obs_history k: the env stacks k frames (newest first), snapshots / runners / C++ know about it."""
    from rl_onnx_cpp_engine import _io_spec, obs_history
    tmp = tempfile.mkdtemp()
    c = _cfg(tmp)
    c.network.obs_history = 3
    env = BB8BalanceEnv(c, seed=0)
    o, _ = env.reset(seed=0)
    n = env.observation_space.shape[0] // 3
    assert env.observation_space.shape[0] == 3 * n and o.shape == env.observation_space.shape
    assert np.allclose(o[:n], o[n:2 * n]) and np.allclose(o[:n], o[2 * n:])      # first frame repeated
    o2, *_ = env.step(np.zeros(env.action_space.shape))
    assert np.allclose(o2[n:2 * n], o[:n])                                           # shifted by one frame
    names, _sc, _acts = _io_spec(c)
    assert len(names) == 3 * n and names[n].endswith("@t-1") and names[2 * n].endswith("@t-2")
    snap = build_cold_start_snapshot(c)
    assert obs_history(snap) == 3
    r = PolicyRunner(snap)
    a1 = r(o2)
    r.reset()
    assert np.allclose(a1, r(o2))
    files = generate_cpp(snap, os.path.join(tmp, "cpp"))
    src = open(files["h"]).read() + open(files["cpp"]).read()
    assert re.search(r"kObsHistory\s*=\s*3;", src) and "g_hist_full" in src


def test_robustness_schedule_and_reward_shaping():
    from config_and_distributions import RobustnessSchedule, group_level, all_group_levels
    rs = RobustnessSchedule()
    assert group_level(rs, "imu", 0.0) == 0.0 and abs(group_level(rs, "imu", 0.2) - 0.5) < 1e-9
    assert group_level(rs, "pushes", 0.5) == 0.0 and group_level(rs, "pushes", 1.0) == 1.0
    lv = all_group_levels(rs, 0.45)
    assert lv["imu"] == 1.0 and 0 < lv["head"] < 1 and lv["terrain"] == 0.0
    rs.staggered = False
    assert all(abs(v - 0.3) < 1e-9 for v in all_group_levels(rs, 0.3).values())
    # a group at level 0 draws exactly its nominal value
    c = default_config()
    env = BB8BalanceEnv(c, seed=3)
    env.set_difficulty(0.25)                     # head group (0.3..0.7) still off
    env.reset(seed=3)
    assert env.p["cog"].tolist() == [0.0, 0.0, 0.0] and env.p["head_mass"] == c.robot.head_mass_kg
    # reward shaping: getting closer to upright pays, hanging at the same tilt costs
    w = c.episode.reward
    env.prev_tilt_deg = 6.0
    _r, terms = env._reward(np.zeros(39), np.zeros(3), np.radians(5.0))
    assert abs(terms["tilt_progress"] - w.tilt_progress * 1.0) < 1e-6 and "stagnation" not in terms
    env.prev_tilt_deg = 5.0
    _r, terms = env._reward(np.zeros(39), np.zeros(3), np.radians(5.005))
    assert terms["stagnation"] == -w.stagnation
    env.prev_tilt_deg = 1.0
    _r, terms = env._reward(np.zeros(39), np.zeros(3), np.radians(1.0))
    assert "stagnation" not in terms                                              # inside the dead zone
    snap = env.console_snapshot()
    assert {"ep", "t", "tilt", "ret", "draw", "shifted"} <= set(snap)


def test_project_files_and_schema_migration():
    from config_and_distributions import CONFIG_SCHEMA_VERSION
    from project import load_project, save_project
    tmp = tempfile.mkdtemp()
    old = default_config().to_dict()
    old.pop("schema_version", None)
    old.pop("robustness", None)
    old["episode"]["reward"].pop("tilt_progress", None)
    c = AppConfig.from_dict(old)                                   # an old (v1) file
    assert c.schema_version == CONFIG_SCHEMA_VERSION and c.episode.reward.tilt_progress == 0.5
    c.robot.head_cog_offset_x_m = 0.012
    c.workspace_dir = "/somewhere/else"
    p = save_project(os.path.join(tmp, "my_robot"), c, name="My robot", notes="slope tests")
    assert p.endswith(".bb8proj")
    base = _cfg(tmp)
    c2, meta = load_project(p, base=base)
    assert meta["name"] == "My robot" and c2.robot.head_cog_offset_x_m == 0.012
    assert c2.workspace_dir == tmp                                 # PC-specific parts come from this PC


def test_sensitivity_and_log_replay():
    from classical_controller import controller_from_config
    from replay import explain_gap, load_run_log, replay_log, simulated_run_log, write_run_log
    from sensitivity import PARAMS, changed_config
    c = default_config()
    # every value in the sensitivity list really changes the simulated robot
    hm = [x for x in PARAMS if x[0] == "Head mass"][0]
    c2 = changed_config(c, hm[1], hm[2], hm[3], 1.0, 10.0)
    e1, e2 = BB8BalanceEnv(c, seed=0), BB8BalanceEnv(c2, seed=0)
    for e in (e1, e2):
        e.set_difficulty(0.0)
        e.reset(seed=0)
    assert e2.p["head_mass"] > e1.p["head_mass"] * 1.05
    # replay: a simulated run matches the simulator; a wrong CoM value shows up as a gap and is named
    tmp = tempfile.mkdtemp()
    log = simulated_run_log(c, controller_from_config(c), seconds=4.0)
    path = write_run_log(os.path.join(tmp, "run.csv"), log)
    L = load_run_log(path)
    good = replay_log(c, L, window_s=0.5)
    bad_cfg = c.copy()
    bad_cfg.robot.head_cog_offset_x_m += 0.015
    bad = replay_log(bad_cfg, L, window_s=0.5)
    assert good.end_error_deg < 1.0 and bad.end_error_deg > 2 * good.end_error_deg, (good.summary(), bad.summary())
    params = [x for x in PARAMS if x[0] in ("Head CoM offset (front)", "Ball mass", "Wheel diameter")]
    rows = explain_gap(bad_cfg, L, percent=10.0, params=params)
    assert rows[0]["label"] == "Head CoM offset (front)" and rows[0]["best_sign"] < 0


def test_training_queue_store():
    from training_queue import TrainingQueue
    tmp = tempfile.mkdtemp()
    q = TrainingQueue(tmp)
    c = _cfg(tmp)
    a = q.add(c, "first")
    c.training.total_timesteps = 1234
    b = q.add(c, "second")
    q.move(b.id, -1)
    assert [i.name for i in q.items] == ["second", "first"] and q.next_item().name == "second"
    q.mark(q.next_item(), "running", os.path.join(tmp, "s1"))
    q2 = TrainingQueue(tmp)                                   # app restarted during the run
    assert [i.state for i in q2.items] == ["stopped", "waiting"] and q2.items[0].session_dir.endswith("s1")
    assert q2.items[0].cfg().training.total_timesteps == 1234 and "1,234 steps" in q2.items[0].describe()
    q2.requeue(q2.items[0].id)
    q2.remove(a.id)
    assert [i.state for i in q2.items] == ["waiting"]


def test_masses_lagrange_reward_and_encoders():
    """Ball / head mass are constants; Lagrange reward with encoder odometry; analog encoders (sim + Jetson)."""
    from classical_controller import controller_from_config
    c = default_config()
    assert c.robot.ball_mass_kg == 0.955 and c.robot.head_mass_kg == 1.485
    assert not hasattr(c.randomization.ball, "mass_kg") and not hasattr(c.randomization.head, "mass_kg")
    env = BB8BalanceEnv(c, seed=1)
    env.set_difficulty(1.0)
    env.reset(seed=1)
    assert env.p["ball_mass"] == 0.955 and env.p["head_mass"] == 1.485          # full randomisation: unchanged
    assert abs(env.model.body_mass[env.ball_bid] - 0.955) < 1e-9
    # old files: a constant ball mass is kept, a range (the old 2-3 kg estimate) is dropped for the default
    old = default_config().to_dict()
    old["schema_version"] = 2
    old["randomization"]["ball"]["mass_kg"] = DP.const(1.2, "kg").__dict__
    old["randomization"]["head"]["mass_kg"] = DP.uniform(2.0, 2.4, "kg").__dict__
    old["robot"].pop("ball_mass_kg")
    assert AppConfig.from_dict(old).robot.ball_mass_kg == 1.2
    old["randomization"]["ball"]["mass_kg"] = DP.uniform(2.0, 3.0, "kg").__dict__
    assert AppConfig.from_dict(old).robot.ball_mass_kg == 0.955
    # Lagrange reward: upright V_n ~ 1, terms present; odometry from the encoders follows the real ball
    c.episode.reward.mode = "lagrange"
    c.disturbance.enabled = True
    env = BB8BalanceEnv(c, seed=5, training=False)
    env.set_difficulty(1.0)
    _o, info = env.reset(seed=5)
    ctrl = controller_from_config(c)
    o, worst = info["obs_full"], 0.0
    for _ in range(1500):
        _o, _r, term, _t, info = env.step(ctrl(o))
        o = info["obs_full"]
        true = env.ball_pos()[:2] - np.array([c.episode.spawn_x_m, c.episode.spawn_y_m])
        worst = max(worst, abs(np.linalg.norm(true) - np.linalg.norm(env.odo_pos)))
        assert not term
    t = info["reward_terms"]
    assert set(t) >= {"lagrange_V", "lagrange_T", "drift_odometry"} and "upright" not in t, t
    e = env.energies()
    assert 0.9 < e["V_n"] <= 1.0 and e["T_J"] >= 0.0 and e["V_J"] > 0.0
    assert worst < 0.05, worst
    # the robot READS that odometry: home-direction inputs = -odometry, turned into the current heading frame
    da = o[2] - env._odo_yaw0
    ev_ = -env.odo_pos
    want = [np.cos(da) * ev_[0] + np.sin(da) * ev_[1], -np.sin(da) * ev_[0] + np.cos(da) * ev_[1]]
    assert np.allclose(o[15:17], want, atol=1e-9), (o[15:17], want)
    # analog encoders in the simulator: coarser, noisier speed than I2C
    def enc_noise(iface, bits):
        cc = default_config()
        cc.robot.encoder_interface, cc.robot.encoder_adc_bits = iface, bits
        ev = BB8BalanceEnv(cc, seed=2, training=False)
        ev.set_difficulty(0.0)
        ev.reset(seed=2)
        return np.std([ev._observe()[9] - ev.enc_vel[0] for _ in range(400)])
    assert enc_noise("analog", 10) > 2 * enc_noise("i2c", 12)
    # Jetson runner: ADC frames / decoding / angle; I2C needs three different buses
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deployment_jetson"))
    import jetson_control_loop as J
    assert J.adc_frame("mcp3208", 5) == [0x07, 0x40, 0x00] and J.adc_frame("mcp3008", 2) == [0x01, 0xA0, 0x00]
    assert J.adc_decode("mcp3208", [0, 0x0A, 0xBC]) == 0xABC and J.adc_decode("mcp3008", [0, 0x03, 0xFF]) == 1023
    assert abs(J.analog_to_angle(2048, 12) - np.pi) < 2e-3 and J.analog_to_angle(4095, 12) < 2 * np.pi
    opened = []
    enc = J.make_encoders({"encoder_i2c_buses": [0, 1, 7], "i2c_bus": 1}, "IMU", lambda n: opened.append(n) or n)
    assert enc.buses == [0, "IMU", 7] and opened == [0, 7] and enc.mux is None
    try:
        J.make_encoders({"encoder_i2c_buses": [1, 1, 2]}, "IMU", lambda n: n)
        raise AssertionError("two encoders on one bus must be refused")
    except SystemExit as ex:
        assert "0x36" in str(ex)



def test_wheel_acceleration_limit():
    """Max wheel acceleration: the command never changes faster than the limit; the policy sees the limited
    command; the Jetson package carries the setting."""
    from classical_controller import controller_from_config
    from deployment_package import hw_config_from_app
    c = default_config()
    c.robot.max_wheel_accel_rads2 = 300.0
    env = BB8BalanceEnv(c, seed=1, training=False)
    env.set_difficulty(1.0)
    _o, info = env.reset(seed=1)
    ctrl, o, prev = controller_from_config(c), info["obs_full"], np.zeros(3)
    da = 300.0 * env.dt_ctrl / c.robot.stepper_max_speed_rads
    for _ in range(300):
        _o, _r, term, _t, info = env.step(np.ones(3) if _ < 20 else ctrl(o))    # a jump the limit must soften
        o = info["obs_full"]
        assert np.all(np.abs(env.prev_action - prev) <= da + 1e-12)
        assert np.allclose(o[17:20], env.prev_action)                      # the policy reads the limited command
        prev = env.prev_action.copy()
        assert not term
    assert hw_config_from_app(c)["max_wheel_accel_rads2"] == 300.0



def test_head_on_tilting_board():
    """Physical test 'head only': wheels hold the head on a moderate slope, odometry follows driven motion,
    both reward functions every step, the climb penalty stays bounded, the Jetson runner uses the same model."""
    import math
    import head_board_env as H
    c = default_config()
    c.model_type = "head_board"
    env = H.HeadBoardEnv(c, seed=1, training=False)
    # wheels held on a 15 deg slope (board tilting there smoothly): the head stays put
    env.reset(seed=0)
    env.tilt_max, env.next_change = 1.0, 1e9
    env.rate[:] = [math.radians(10), 0.0]
    while env.ang[0] < math.radians(15):
        for _ in range(env.n_sub):
            env._substep(np.zeros(3))
    env.rate[:] = 0.0
    p0 = env.pos_board().copy()
    for _ in range(200):
        for _ in range(env.n_sub):
            env._substep(np.zeros(3))
    assert np.linalg.norm(env.pos_board() - p0) < 0.01 and env.head_tilt_on_board() < 0.05
    # driving on a level board: encoder odometry follows the real motion (no slip there)
    c2 = c.copy()
    c2.head_board.max_tilt_deg = 0.0
    env2 = H.HeadBoardEnv(c2, seed=2, training=False)
    _o, info = env2.reset(seed=2)
    a = H.kiwi_matrix(c2) @ np.array([0.10, 0.05, 0.0]) / c2.robot.wheel_radius_m / H.max_cmd(c2)
    for _ in range(150):
        _o, _r, term, _t, info = env2.step(a)
    true = np.array(info["pos_board"]) - env2.start_board
    assert np.linalg.norm(true) > 0.15 and np.linalg.norm(np.array(info["odometry"]) - true) < 0.02, (true, info)
    assert set(info["reward_all"]) == {"hold", "climb"} and "close" in info["reward_terms_all"]["hold"]
    # the training plot's "tilt" is the head's tilt on the board (it rocks a little while driving), not the
    # board angle (that is board_limit_deg); a level board -> board limit 0
    st = env2.episode_stats()
    assert 0.0 <= st["mean_tilt_deg"] <= st["max_tilt_deg"] < 5.0 and st["board_limit_deg"] == 0.0, st
    assert "too_fast" not in info["reward_terms_all"]["climb"]                     # 0.11 m/s: below 0.15
    env2.data.qvel[env2.head_d:env2.head_d + 2] = [0.7, 0.0]                      # sliding at 0.7 m/s
    terms = env2._rewards()["climb"][1]
    assert -c2.head_board.fall_penalty <= terms["too_fast"] < -1.0                 # exponential, but capped
    # inputs follow the plan: IMU (speed, acceleration, angle) [+ position offset for 'hold']
    assert H.obs_spec(c)[0][-2:] == ["pos_dx_m", "pos_dy_m"] and len(H.obs_spec(c)[0]) == 11
    c3 = c.copy()
    c3.head_board.task = "climb"
    assert len(H.obs_spec(c3)[0]) == 9
    # physical limits shown in the app; the Jetson runner uses the same wheel model
    from head_board_panel import physical_limits
    grip, tip = physical_limits(c)
    assert 20 < grip < 28 and 24 < tip < 32
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deployment_jetson"))
    import jetson_control_loop as J
    rc = c.robot
    hw = {"zenith_angle_deg": rc.zenith_angle_deg, "ball_radius_m": rc.ball_radius_m,
          "wheel_azimuths_deg": rc.wheel_azimuths_deg}
    assert np.allclose(J.head_board_odometry_matrix(hw), H.kiwi_matrix(c))
    # an exported network carries its task, so the runner switches to the head loop by itself
    tmp = tempfile.mkdtemp()
    c.workspace_dir = tmp
    p = export_onnx(build_cold_start_snapshot(c), os.path.join(tmp, "head.onnx"))
    pol = J.OnnxPolicy(p)
    assert pol.task == "head_board_hold" and pol.obs_names[-1] == "pos_dy_m"
    r = PolicyRunner(onnx_path=p)
    assert list(r.idx) == list(range(11))                       # task layout, not the robot's channel order


def test_reward_functions_csv():
    """Every reward function every step (not only the one trained with): CSV columns + per-episode returns."""
    import csv as _csv
    from classical_controller import controller_from_config
    from reward_export import step_values, write_reward_csv
    from rl_onnx_cpp_engine import reward_function_names
    c = default_config()
    c.episode.reward.mode = "lagrange"
    env = BB8BalanceEnv(c, seed=1, training=False)
    _o, info = env.reset(seed=1)
    ctrl, o, frames = controller_from_config(c), info["obs_full"], []
    for k in range(120):
        _o, r, _te, _tr, info = env.step(ctrl(o))
        o = info["obs_full"]
        assert abs(r - info["reward_all"]["lagrange"]) < 1e-12
        frames.append({"t": info["time"], "vals": step_values(r, info["reward_all"], info["reward_terms_all"])})
    path = os.path.join(tempfile.mkdtemp(), "r.csv")
    assert write_reward_csv(frames, path) == 120
    rows = list(_csv.DictReader(open(path)))
    assert {"reward_standard", "reward_lagrange", "return_standard", "return_lagrange", "standard.upright",
            "lagrange.lagrange_V"} <= set(rows[0])
    assert abs(float(rows[-1]["return_lagrange"]) - env.returns_all["lagrange"]) < 1e-3 * max(1, abs(env.returns_all["lagrange"]))
    st = env.episode_stats()
    assert "return_standard" in st and "return_lagrange" in st
    c.model_type = "head_board"
    assert reward_function_names(c) == ["hold", "climb"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print(f"{name}: OK ({time.time() - t:.1f}s)")


def test_project_trained_model_status():
    """A project knows its trained networks: sessions name the project (also after a later first save), the
    newest of the project's model type is found, and settings changed since training are listed by tab."""
    import json as _json
    from model_status import changed_tabs, find_model, link_session, project_models
    tmp = tempfile.mkdtemp()
    c = default_config()
    c.workspace_dir = tmp
    c.model_type = "head_board"
    proj = os.path.join(tmp, "projects", "head.bb8proj")
    sd = os.path.join(tmp, "head_board_rl", "sessions", "session_20261217_120000")
    os.makedirs(sd)
    _json.dump(c.to_dict(), open(os.path.join(sd, "config.json"), "w"))
    open(os.path.join(sd, "latest_model.zip"), "w").write("x")
    _json.dump({"project": None}, open(os.path.join(sd, "session.json"), "w"))
    assert find_model(c, proj) is None                         # trained before the project was saved
    link_session(sd, proj, "head")
    m = find_model(c, proj)
    assert m is not None and m.linked and m.resume.endswith("latest_model.zip") and m.onnx is None
    assert m.changed == [] and changed_tabs(c, sd) == []
    c.head_board.max_tilt_deg = 12.0
    c.training.total_timesteps *= 2                            # a longer run does not change the task
    assert changed_tabs(c, sd) == ["Head test"]
    assert project_models(tmp, proj, "bb8") == []              # another model type of the same project


def test_head_board_verification_controllers():
    """'No controller' (motors off) vs. held wheels on the same board motion: the head rolls away without its
    motors; the curriculum's first level is a set share of the max tilt; the episode ends when a wheel leaves
    the board (the head can not swing under it); pads do not sink into the board."""
    import math
    import head_board_env as H
    c = default_config()
    c.model_type = "head_board"
    raw = H.evaluate(H.RawController(), c, episodes=2, difficulty=1.0, seed=5)
    held = H.evaluate(H.HeldController(), c, episodes=2, difficulty=1.0, seed=5)
    assert raw["mean_survival_s"] < held["mean_survival_s"] and raw["falls"] == 2, (raw, held)
    assert held["board_max_deg"] > c.head_board.max_tilt_deg - 0.5      # the 3D view / compare reach max tilt
    # the tasks leave room for a controller: go to the target (held wheels stay where they are) and climb
    hand = H.evaluate(H.baseline(c), c, episodes=2, difficulty=1.0, seed=5)
    assert held["mean_drift_m"] > 0.15 and hand["mean_drift_m"] < 0.6 * held["mean_drift_m"], (held, hand)
    assert hand["score"] > held["score"] + 10
    cc = c.copy()
    cc.head_board.task = "climb"
    up = H.evaluate(H.baseline(cc), cc, episodes=2, difficulty=1.0, seed=5)
    still = H.evaluate(H.HeldController(), cc, episodes=2, difficulty=1.0, seed=5)
    assert up["mean_climb_ms"] > 0.008 > abs(still["mean_climb_ms"]) and up["score"] > still["score"], (up, still)
    # the target: observed as head - target; it moves once; the deadband zeroes tiny commands
    e = H.HeadBoardEnv(c, seed=0, training=False)
    _o, info = e.reset(seed=3)
    r0 = np.linalg.norm(e.target)
    assert c.head_board.target_min_m - 1e-9 <= r0 <= c.head_board.target_max_m + 1e-9
    assert np.allclose(info["obs_full"][9:11], -e.target, atol=1e-9) and len(e.target_times) == 1
    t0 = e.target.copy()
    _o, _r, _te, _tr, info = e.step(np.full(3, 0.02))
    assert np.allclose(info["wheel_cmd"], 0.0)                           # below the deadband
    while e.target_times:
        e.step(np.zeros(3))
    assert not np.allclose(e.target, t0)
    env = H.HeadBoardEnv(c, seed=0, training=False)
    c.head_board.curriculum_start_frac = 0.5
    env.set_difficulty(0.0)
    env.reset(seed=0)
    assert abs(math.degrees(env.tilt_max) - 0.5 * c.head_board.max_tilt_deg) < 1e-6
    env.set_difficulty(1.0)
    env.reset(seed=0)
    assert abs(math.degrees(env.tilt_max) - c.head_board.max_tilt_deg) < 1e-6
    assert not env.wheel_off_board()
    env.data.qpos[env.head_q:env.head_q + 2] = [c.head_board.board_size_m / 2 - 0.05, 0.0]   # a wheel past the edge
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    assert env.wheel_off_board()
    env.reset(seed=0)
    for _ in range(100):                                                 # standing: pads stay on the surface
        env.step(np.zeros(3))
    Rb = H._rot(*env.ang)
    assert min((Rb.T @ env.data.geom_xpos[g])[2] for g in env.pad_gid) > H.PAD_R - 0.001
