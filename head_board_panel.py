"""
head_board_panel.py
===================

Configuration tab "Head test" for the model "Head only on tilting board" (head_board_env.py): task, board motion,
grip, reward weights, the physical limits of this head on a slope, which controller drives the 3D view, and
training.
"""
from __future__ import annotations

import math
import os

from PySide6 import QtWidgets

from config_and_distributions import task_workspace

FIELDS = [
    ("Board", [("board_size_m", "Board size", 0.5, 5.0, 0.1, 2, "m"),
               ("max_tilt_deg", "Max tilt (roll and pitch)", 0.0, 45.0, 1.0, 1, "°"),
               ("rate_sigma_degs", "Tilt speed σ", 0.0, 90.0, 1.0, 1, "°/s"),
               ("rate_clip_degs", "Tilt speed limit", 0.0, 120.0, 1.0, 1, "°/s"),
               ("rate_change_s", "New tilt speed every", 0.1, 10.0, 0.1, 2, "s"),
               ("episode_s", "Episode length", 2.0, 120.0, 1.0, 1, "s"),
               ("wheel_grip", "Wheel grip μ", 0.1, 2.0, 0.05, 2, ""),
               ("max_wheel_speed_rads", "Max wheel speed (action = 1)", 1.0, 60.0, 1.0, 1, "rad/s")]),
    ("Hold reward (stay at the start)", [("hold_weight", "Closeness weight", 0.0, 100.0, 0.1, 3, ""),
                                         ("hold_scale_m", "Closeness scale", 0.01, 2.0, 0.01, 3, "m"),
                                         ("progress_weight", "Progress (per m)", 0.0, 1000.0, 1.0, 2, ""),
                                         ("overshoot_weight", "Overshoot penalty (per m/s)", 0.0, 100.0, 0.1, 3, ""),
                                         ("overshoot_radius_m", "Overshoot radius", 0.0, 1.0, 0.01, 3, "m"),
                                         ("far_penalty", "Distance penalty × (e^(d/scale) − 1)", 0.0, 100.0, 0.05, 3,
                                          ""),
                                         ("far_scale_m", "Distance penalty scale", 0.01, 2.0, 0.01, 3, "m")]),
    ("Climb reward (drive uphill)", [("climb_weight", "Climb weight (per m/s up)", 0.0, 1000.0, 1.0, 2, ""),
                                     ("slow_speed_ms", "Too slow below (reward halved)", 0.0, 1.0, 0.01, 3, "m/s"),
                                     ("fast_speed_ms", "Too fast above", 0.0, 2.0, 0.01, 3, "m/s"),
                                     ("fast_penalty", "Too-fast penalty × (e^(k·Δv/0.01) − 1)", 0.0, 100.0, 0.01, 3,
                                      ""),
                                     ("fast_growth", "Too-fast growth k (per 0.01 m/s)", 0.0, 10.0, 0.1, 2, "")]),
    ("Both", [("fall_penalty", "Fall / off-board penalty", 0.0, 1000.0, 1.0, 1, "")]),
]


def physical_limits(cfg) -> tuple:
    """(grip limit, tip-over limit) in degrees of board slope for this head, worst direction.
    Grip: the wheels only push tangentially; holding against a slope needs tan(a) <= mu / 2.
    Tip-over: the centre of mass leaves the support triangle (inradius L/2 at height h)."""
    rc, hb = cfg.robot, cfg.head_board
    th = math.radians(rc.zenith_angle_deg)
    L = rc.ball_radius_m * math.sin(th)
    h = rc.ball_radius_m * (1 - math.cos(th)) + rc.head_cog_height_m
    return math.degrees(math.atan(0.5 * hb.wheel_grip)), math.degrees(math.atan(0.5 * L / max(h, 1e-6)))


class HeadBoardPanel(QtWidgets.QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self.model_path = None                    # set by the model card's 'Simulate it' (else workspace best)
        hb = mw.cfg.head_board
        v = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(
            "Physical test <b>head only</b>: the BB-8 head on its three omniwheels on a flat board that people tilt "
            "by hand (roll and pitch). On a flat surface the wheels drive tangentially, like a three-wheel omni "
            "robot, so the encoders give the head's position (as long as the wheels do not slip). Everything this "
            "model needs is on this tab (head geometry and motors: Robot tab). Results go to "
            "<i>workspace/head_board_rl/</i>.")
        info.setWordWrap(True)
        info.setObjectName("muted")
        v.addWidget(info)
        g = QtWidgets.QGroupBox("Task")
        f = QtWidgets.QFormLayout(g)
        self.task = QtWidgets.QComboBox()
        self.task.addItem("Stay at the start position (encoder odometry)", "hold")
        self.task.addItem("Drive uphill (IMU only)", "climb")
        self.task.setCurrentIndex(max(0, self.task.findData(hb.task)))
        self.task.setToolTip("Hold: inputs IMU + the X/Y offset from the start (from the wheel encoders).\n"
                             "Climb: inputs IMU only. Both reward functions are computed every step (reward CSV).")
        self.task.currentIndexChanged.connect(self._task_changed)
        f.addRow("Task", self.task)
        self.limits = QtWidgets.QLabel("")
        self.limits.setWordWrap(True)
        f.addRow(self.limits)
        v.addWidget(g)
        for title, rows in FIELDS:
            g = QtWidgets.QGroupBox(title)
            f = QtWidgets.QFormLayout(g)
            for attr, label, lo, hi, step, dec, unit in rows:
                sp = QtWidgets.QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setSingleStep(step)
                sp.setDecimals(dec)
                if unit:
                    sp.setSuffix(" " + unit)
                sp.setValue(float(getattr(hb, attr)))
                sp.valueChanged.connect(lambda val, a=attr: self._set(a, val))
                f.addRow(label, sp)
            v.addWidget(g)
        g = QtWidgets.QGroupBox("Run and train")
        f = QtWidgets.QFormLayout(g)
        self.driver = QtWidgets.QComboBox()
        self.driver.addItem("Hand-written controller", "baseline")
        self.driver.addItem("Trained network (best_policy.onnx)", "best")
        self.driver.addItem("Wheels held still", "zero")
        self.driver.setToolTip("What drives the head in the 3D view (only for watching; training is separate)")
        self.driver.currentIndexChanged.connect(self._driver_changed)
        f.addRow("3D view driven by", self.driver)
        tc = mw.cfg.training
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(20_000, 100_000_000)
        self.steps.setSingleStep(250_000)
        self.steps.setGroupSeparatorShown(True)
        self.steps.setValue(int(tc.total_timesteps))
        self.steps.valueChanged.connect(lambda n: self._set_training("total_timesteps", int(n)))
        self.steps.setToolTip("How long one training run lasts. 'Continue training' adds a run of this length.")
        f.addRow("Training steps", self.steps)
        self.envs = QtWidgets.QSpinBox()
        self.envs.setRange(1, 64)
        self.envs.setValue(int(tc.n_envs))
        self.envs.valueChanged.connect(lambda n: self._set_training("n_envs", int(n)))
        self.envs.setToolTip("Simulations that run at the same time (about one per CPU core)")
        f.addRow("Parallel simulations", self.envs)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("▶ Train new (PPO)")
        b.setObjectName("accent")
        b.clicked.connect(self.train)
        row.addWidget(b)
        b2 = QtWidgets.QPushButton("Stop training")
        b2.clicked.connect(self.mw.stop_training)
        row.addWidget(b2)
        f.addRow(row)
        v.addWidget(g)
        v.addStretch(1)
        self._update_limits()

    def _set(self, attr, val):
        setattr(self.mw.cfg.head_board, attr, float(val))
        self.mw.mark_dirty()
        self._update_limits()
        if self.mw.cfg.model_type == "head_board" and attr in ("board_size_m", "wheel_grip"):
            self.mw.rebuild_sim()

    def _driver_changed(self, _i):
        if self.mw.cfg.model_type == "head_board":
            self.mw.rebuild_sim()
        if hasattr(self.mw, "lbl_policy_badge"):
            self.mw.update_viewport_badges()

    def _set_training(self, attr, val):
        setattr(self.mw.cfg.training, attr, val)
        self.mw.mark_dirty()

    def _task_changed(self, i):
        self.mw.cfg.head_board.task = self.task.itemData(i)
        self.mw.mark_dirty()
        if self.mw.cfg.model_type == "head_board":
            self.mw.rebuild_sim()

    def _update_limits(self):
        grip, tip = physical_limits(self.mw.cfg)
        mx = self.mw.cfg.head_board.max_tilt_deg
        combined = math.degrees(math.atan(math.hypot(math.tan(math.radians(mx)), math.tan(math.radians(mx)))))
        warn = combined > min(grip, tip)
        self.limits.setText(
            f"This head on a slope (worst direction): the wheels can hold it up to <b>{grip:.0f}°</b> (grip μ = "
            f"{self.mw.cfg.head_board.wheel_grip:g}), it tips over at <b>{tip:.0f}°</b> (centre of mass "
            f"height vs. wheel spacing). Max tilt {mx:g}° on both axes is a slope of up to {combined:.0f}°"
            + (f" - <span style='color:#e5484d'>past the {'grip' if grip <= tip else 'tip-over'} limit when both "
               "axes are near their limit at once: the head slides or tips there, whatever the controller does "
               "(the curriculum stops where it fails).</span>" if warn else "."))

    def controller(self):
        """The policy for the 3D view."""
        import head_board_env as H
        key = self.driver.currentData()
        if key == "best":
            p = self.model_path or os.path.join(task_workspace(self.mw.cfg), "best_policy.onnx")
            if os.path.isfile(p):
                from rl_onnx_cpp_engine import PolicyRunner
                return PolicyRunner(onnx_path=p)
            self.mw.log("No trained head-on-board network yet - the hand-written controller drives the 3D view")
        if key == "zero":
            import numpy as np
            return lambda _o: np.zeros(3)
        return H.baseline(self.mw.cfg)

    def train(self):
        mw = self.mw
        if mw.cfg.model_type != "head_board":
            i = mw.model_combo.findText("Head only on tilting board")
            mw.model_combo.setCurrentIndex(i)
            mw._model_changed(i)
        mw.resume_path = mw.loaded_session_dir = None          # a new network (continue: the card at the top)
        mw.start_training()
        mw.right_tabs.setCurrentWidget(mw.train_plots)


__all__ = ["HeadBoardPanel", "physical_limits"]
