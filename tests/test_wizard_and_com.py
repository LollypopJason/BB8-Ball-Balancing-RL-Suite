"""
tests/test_wizard_and_com.py
============================

Tests for:
1. Nominal Head CoM offset (config, MJCF, MuJoCo inertial, classical equilibrium compensation).
2. Randomized ground flatness / floor slope in BB8BalanceEnv.
3. Upgraded C++ policy export (NaN/Inf safety, policy_forward_safe, SensorInput/MotorOutput, policy_selftest).
4. Setup & Training Wizard (criteria mapping, session save/load round-trip, offscreen UI walkthrough).
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from bb8_gym_env import BB8BalanceEnv
from classical_controller import controller_from_config
from config_and_distributions import (
    DP,
    AppConfig,
    apply_robustness_preset,
    default_config,
)
from mjcf_generator import generate_bb8_xml
from rl_onnx_cpp_engine import build_cold_start_snapshot, generate_cpp
from setup_wizard import WizardSession, apply_criteria_to_config, default_criteria


def test_head_com_offset_physics_and_classical_balance():
    cfg = apply_robustness_preset(default_config(), "ideal")
    cfg.robot.head_cog_offset_x_m = 0.015
    cfg.robot.head_cog_offset_y_m = -0.010
    cfg.episode.max_episode_s = 8.0

    # JSON round-trip preserves nominal head CoM offset
    cfg2 = AppConfig.from_json(cfg.to_json())
    assert math.isclose(cfg2.robot.head_cog_offset_x_m, 0.015, abs_tol=1e-9)
    assert math.isclose(cfg2.robot.head_cog_offset_y_m, -0.010, abs_tol=1e-9)

    # MJCF embeds the offset in head inertial & head_cog site
    xml = generate_bb8_xml(cfg2)
    assert 'pos="0.01500 -0.01000 ' in xml

    # Env reflects nominal head ipos and classical controller balances with equilibrium lean
    env = BB8BalanceEnv(cfg2, seed=0, training=False)
    assert np.allclose(env.nom_head_ipos[:2], [0.015, -0.010], atol=1e-5)

    ctrl = controller_from_config(cfg2)
    assert abs(ctrl.p.tilt_offset_x) > 0.02
    assert abs(ctrl.p.tilt_offset_y) > 0.01
    obs, _ = env.reset(seed=0)
    ctrl.reset()
    fallen = False
    for _ in range(500):  # 5 seconds at 100 Hz
        a = ctrl(env._observe())
        obs, r, term, trunc, info = env.step(a)
        if info.get("fallen"):
            fallen = True
            break
    assert not fallen, "Classical controller failed to balance with offset head CoM"
    env.close()


def test_ground_flatness_slope_randomization():
    cfg = apply_robustness_preset(default_config(), "ideal")
    cfg.terrain.off_ideal_nominal = False
    cfg.terrain.ground_tilt_deg = DP.const(4.5, "deg", 0.0, 20.0)
    env = BB8BalanceEnv(cfg, seed=1, training=False)
    env.reset(seed=1)
    assert env.floor_gid >= 0
    q = env.model.geom_quat[env.floor_gid]
    # Non-identity quaternion for 4.5 deg tilt: w = cos(4.5 deg / 2)
    assert abs(float(q[0]) - math.cos(math.radians(4.5) / 2.0)) < 1e-4
    # Step a few times and ensure finite state
    for _ in range(20):
        obs, _, _, _, _ = env.step(np.zeros(3))
        assert np.all(np.isfinite(obs))
    env.close()


def test_robustness_presets_preserve_head_com_offset():
    base = default_config()
    base.robot.head_cog_offset_x_m = 0.018
    base.robot.head_cog_offset_y_m = 0.007
    for tier in ("ideal", "mild", "real_world", "aggressive"):
        c = apply_robustness_preset(base, tier)
        assert math.isclose(c.robot.head_cog_offset_x_m, 0.018, abs_tol=1e-9)
        assert math.isclose(c.robot.head_cog_offset_y_m, 0.007, abs_tol=1e-9)
        if tier == "ideal":
            assert c.terrain.off_ideal_nominal is True
            assert not c.disturbance.enabled
        elif tier == "real_world":
            assert c.terrain.ground_tilt_deg.high >= 3.0
            assert c.terrain.rough_heightfield is True
            assert c.disturbance.enabled is True


def test_cpp_policy_export_safety_and_selftest():
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")
    cfg = default_config()
    cfg.robot.head_cog_offset_x_m = 0.012
    cfg.robot.head_cog_offset_y_m = -0.008
    snap = build_cold_start_snapshot(cfg, seed=7)
    with tempfile.TemporaryDirectory() as tmp:
        files = generate_cpp(snap, tmp)
        header = open(files["h"]).read()
        assert "kHeadCogOffsetX" in header
        assert "kControlHz" in header
        assert "policy_selftest" in header
        assert "struct SensorInput" in header

        main_cpp = os.path.join(tmp, "verify.cpp")
        with open(main_cpp, "w") as f:
            f.write(
                '#include "bb8_policy_inference.h"\n'
                '#include <cmath>\n'
                '#include <cstdio>\n'
                '#include <limits>\n'
                'int main() {\n'
                '  if (!bb8::policy_selftest(1e-4f)) return 1;\n'
                '  if (bb8_policy_selftest_c(1e-4f) != 1) return 2;\n'
                '  // NaN input must be caught by policy_forward_safe and zeroed\n'
                '  float bad[bb8::kNumPolicyInputs] = {};\n'
                '  bad[0] = std::numeric_limits<float>::quiet_NaN();\n'
                '  float out[bb8::kNumPolicyOutputs] = {1.f, 1.f, 1.f};\n'
                '  if (bb8::policy_forward_safe(bad, out)) return 3;\n'
                '  for (int i = 0; i < bb8::kNumPolicyOutputs; ++i) if (out[i] != 0.0f) return 4;\n'
                '  // Typed SensorInput / MotorOutput API\n'
                '  bb8::SensorInput s;\n'
                '  s.imu_pitch_rad = 0.05f;\n'
                '  bb8::MotorOutput m = bb8::compute_commands(s);\n'
                '  if (!m.valid) return 5;\n'
                '  s.imu_roll_rad = std::numeric_limits<float>::infinity();\n'
                '  bb8::MotorOutput m2 = bb8::compute_commands(s);\n'
                '  if (m2.valid) return 6;\n'
                '  return 0;\n'
                '}\n'
            )
        exe = os.path.join(tmp, "verify")
        subprocess.check_call([gxx, "-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", exe, main_cpp, files["cpp"]])
        subprocess.check_call([exe])


def test_wizard_criteria_and_session_roundtrip():
    cfg = default_config()
    cfg.robot.head_cog_offset_x_m = 0.020
    crit = default_criteria("aggressive")
    out = apply_criteria_to_config(cfg, mission="waypoint", criteria=crit, reward_preset="tight_hold")
    assert math.isclose(out.robot.head_cog_offset_x_m, 0.020, abs_tol=1e-9)
    assert out.episode.target_enabled is True
    assert out.terrain.ground_tilt_deg.high == pytest.approx(7.0)
    assert out.terrain.rough_heightfield is True
    assert out.randomization.head.cog_dx_m.std == pytest.approx(0.018)
    assert out.disturbance.enabled is True

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "run1.bb8wizard.json")
        sess = WizardSession(
            name="Outdoor BB-8",
            notes="Offset head battery + sloped patio",
            current_step=4,
            completed_steps=[0, 1, 2, 3],
            mission="waypoint",
            robustness_tier="aggressive",
            criteria=crit,
            config=out.to_dict(),
        )
        sess.save(p)
        loaded = WizardSession.load(p)
        assert loaded.name == "Outdoor BB-8"
        assert loaded.current_step == 4
        assert loaded.completed_steps == [0, 1, 2, 3]
        assert loaded.mission == "waypoint"
        assert loaded.to_app_config().robot.head_cog_offset_x_m == pytest.approx(0.020)


def test_push_recovery_mission_differs_from_balance():
    cfg = default_config()
    crit = default_criteria("mild")                 # mild tier: pushes are off for plain balancing
    bal = apply_criteria_to_config(cfg, mission="balance", criteria=crit, reward_preset="balanced")
    rec = apply_criteria_to_config(cfg, mission="push_recovery", criteria=crit, reward_preset="balanced")
    assert not bal.disturbance.enabled
    assert rec.disturbance.enabled and rec.disturbance.magnitude_n.high >= 6.0


def test_wizard_and_ui_offscreen():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtCore, QtWidgets
    QtCore.QStandardPaths.setTestModeEnabled(True)      # never touch the user's real settings
    from main_gui import MainWindow, shutdown_qt
    from setup_wizard import SetupTrainingWizard, WIZARD_STEPS

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as tmp:
        cfg = default_config()
        cfg.workspace_dir = tmp
        win = MainWindow(cfg)
        try:
            # Verify parameter search filter & viewport quick-bar exist
            win.cfg_search.setText("CoM")
            win.cfg_search.setText("")
            assert hasattr(win, "overlay_pills") and "cog" in win.overlay_pills

            # Open Setup & Training Wizard and walk through all steps
            wiz = SetupTrainingWizard(win)
            for idx in range(len(WIZARD_STEPS)):
                wiz._go_to_step(idx)
                assert wiz.session.current_step == idx
            # Changing the nominal ball mass keeps the randomization range (it used to become a constant)
            wiz.cfg.randomization.ball.mass_kg = DP.uniform(2.0, 3.0, "kg", 0.05, 20.0)
            wiz.sp_ball_mass.setValue(5.0)
            bm = wiz.cfg.randomization.ball.mass_kg
            assert bm.is_random() and bm.nominal() == pytest.approx(5.0) and bm.high / bm.low == pytest.approx(1.5)

            # Head shape: dome / lower part / gap / measured inertia
            wiz.sp_head_dome.setValue(120.0)
            wiz.sp_head_collar.setValue(50.0)
            wiz.sp_head_clear.setValue(10.0)
            for sp_, val in zip(wiz.sp_head_I, (0.02, 0.02, 0.03)):
                sp_.setValue(val)
            rc = wiz.cfg.robot
            assert rc.head_dome_height_m == pytest.approx(0.12) and rc.head_collar_height_m == pytest.approx(0.05)
            assert rc.head_clearance_m == pytest.approx(0.01) and rc.head_inertia_kgm2 == pytest.approx([0.02, 0.02, 0.03])

            # Realism criteria -> randomization
            wiz.chk_act_sens.setChecked(True)
            wiz.sp_mount.setValue(1.5)
            wiz.sp_dropout.setValue(4.0)
            wiz.sp_jitter.setValue(12.0)
            r = wiz.cfg.randomization
            assert r.imu.mount_tilt_deg.high == pytest.approx(1.5)
            assert r.imu.dropout_prob.high == pytest.approx(0.04)
            assert r.actuators.loop_jitter_prob.high == pytest.approx(0.12)

            # Parameter uncertainty: stored, and sent live when a training is running
            sent = []
            orig_set_unc, orig_trainer = win.set_uncertainty, win.trainer
            win.set_uncertainty = lambda *a, **k: sent.append(a)
            win.trainer = type("FakeTrainer", (), {"running": True})()
            try:
                wiz.sp_unc_frac.setValue(50.0)
                wiz.sp_unc_pct.setValue(4.0)
            finally:
                win.set_uncertainty, win.trainer = orig_set_unc, orig_trainer
            assert wiz.cfg.uncertainty.percent == pytest.approx(4.0)
            assert wiz.cfg.uncertainty.episode_fraction == pytest.approx(0.5)
            assert sent and sent[-1][0] == pytest.approx(4.0) and "running training" in wiz.lbl_unc_live.text()

            # Set Head CoM offset via pad and apply to MainWindow
            wiz._on_com_pad_moved(0.014, -0.009)
            wiz.apply_to_main_app()
            assert win.cfg.robot.head_cog_offset_x_m == pytest.approx(0.014)
            assert win.cfg.robot.head_cog_offset_y_m == pytest.approx(-0.009)
            assert "+14" in win.lbl_com_badge.text()
            assert win.cfg.robot.head_dome_height_m == pytest.approx(0.12)
            assert win.cfg.uncertainty.percent == pytest.approx(4.0)
            assert not win.sim_running, "applying the wizard must not start the simulation"

            # Save and reload wizard session
            saved_path = wiz.save_session()
            assert saved_path and os.path.isfile(saved_path)
            wiz.load_session_file(saved_path)
            assert wiz.cfg.robot.head_cog_offset_x_m == pytest.approx(0.014)
            wiz.close()
        finally:
            shutdown_qt(app, win)
