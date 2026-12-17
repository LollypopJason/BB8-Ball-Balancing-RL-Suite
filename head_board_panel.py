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
               ("climb_slope_hold_s", "Drive uphill: hold each slope", 0.5, 60.0, 0.5, 1, "s"),
               ("episode_s", "Episode length", 2.0, 120.0, 1.0, 1, "s"),
               ("wheel_grip", "Wheel grip μ", 0.1, 2.0, 0.05, 2, ""),
               ("max_wheel_speed_rads", "Max wheel speed (action = 1)", 1.0, 60.0, 1.0, 1, "rad/s"),
               ("cmd_deadband", "Command deadband (|action| below → 0)", 0.0, 0.3, 0.01, 2, "")]),
    ("Target (go to the target and hold it)", [("target_min_m", "Target distance from", 0.0, 0.9, 0.05, 2, "m"),
                                               ("target_max_m", "Target distance to", 0.0, 0.9, 0.05, 2, "m"),
                                               ("target_moves", "Target moves per episode", 0, 10, 1, 0, "")]),
    ("Hold reward (go to the target and hold it)", [("hold_weight", "Closeness weight", 0.0, 100.0, 0.1, 3, ""),
                                         ("hold_scale_m", "Closeness scale", 0.01, 2.0, 0.01, 3, "m"),
                                         ("progress_weight", "Progress (per m)", 0.0, 1000.0, 1.0, 2, ""),
                                         ("overshoot_weight", "Overshoot penalty (per m/s)", 0.0, 100.0, 0.1, 3, ""),
                                         ("overshoot_radius_m", "Overshoot radius", 0.0, 1.0, 0.01, 3, "m"),
                                         ("far_penalty", "Distance penalty × (e^(d/scale) − 1)", 0.0, 100.0, 0.05, 3,
                                          ""),
                                         ("far_scale_m", "Distance penalty scale", 0.01, 2.0, 0.01, 3, "m"),
                                         ("still_weight", "At the target: penalty per mean |command|", 0.0, 50.0,
                                          0.1, 2, "")]),
    ("Climb reward (drive uphill)", [("climb_weight", "Climb weight (per m/s up)", 0.0, 1000.0, 1.0, 2, ""),
                                     ("slow_speed_ms", "Too slow below (reward halved)", 0.0, 1.0, 0.01, 3, "m/s"),
                                     ("fast_speed_ms", "Too fast above", 0.0, 2.0, 0.01, 3, "m/s"),
                                     ("fast_penalty", "Too-fast penalty × (e^(k·Δv/0.01) − 1)", 0.0, 100.0, 0.01, 3,
                                      ""),
                                     ("fast_growth", "Too-fast growth k (per 0.01 m/s)", 0.0, 10.0, 0.1, 2, "")]),
    ("Both", [("fall_penalty", "Fall / off-board penalty", 0.0, 1000.0, 1.0, 1, "")]),
]


DRIVERS = [("best", "Trained network (best of this project)"),
           ("initial", "Untrained network (0 training steps)"),
           ("file", "Network from a file (.onnx)…"),
           ("baseline", "Hand-written controller"),
           ("zero", "Motors on, wheels held still"),
           ("raw", "No controller (motors off, wheels free)")]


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
        self.file_path = None                     # for 'Network from a file'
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
        self.task.addItem("Go to the target and hold it (encoder odometry)", "hold")
        self.task.addItem("Drive uphill (IMU only)", "climb")
        self.task.setCurrentIndex(max(0, self.task.findData(hb.task)))
        self.task.setToolTip("Hold: inputs IMU + the X/Y offset of the head from the target (wheel encoders). "
                             "The target starts 10-50 cm away and moves once per episode (Target group; 0 / 0 = "
                             "stay at the start position).\n"
                             "Climb: inputs IMU only. Both reward functions are computed every step (reward CSV).")
        self.task.currentIndexChanged.connect(self._task_changed)
        f.addRow("Task", self.task)
        self.limits = QtWidgets.QLabel("")
        self.limits.setWordWrap(True)
        f.addRow(self.limits)
        v.addWidget(g)
        v.addWidget(self._view_group())
        v.addWidget(self._train_group())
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
        v.addStretch(1)
        self._update_limits()

    # ------------------------------------------------------------------ groups
    def _view_group(self) -> QtWidgets.QGroupBox:
        g = QtWidgets.QGroupBox("3D view and verification")
        f = QtWidgets.QFormLayout(g)
        self.driver = QtWidgets.QComboBox()
        for key, text in DRIVERS:
            self.driver.addItem(text, key)
        self.driver.setToolTip(
            "What drives the head in the 3D view (only for watching; training is separate):\n"
            "- Trained network: the best network of this project / workspace\n"
            "- Untrained network: the network training starts from (0 steps) - same inputs, random weights\n"
            "- Network from a file: e.g. the best_policy.onnx of an older or shorter training session\n"
            "- Hand-written controller: simple rule (back to the start / straight uphill)\n"
            "- Motors on, wheels held: every wheel commanded to 0 rad/s, the steppers hold\n"
            "- No controller: motors off, wheels spin freely - the head rolls downhill")
        self.driver.activated.connect(self._driver_picked)
        f.addRow("3D view driven by", self.driver)
        self.level = QtWidgets.QDoubleSpinBox()
        self.level.setRange(0.0, 1.0)
        self.level.setSingleStep(0.1)
        self.level.setDecimals(2)
        self.level.setValue(1.0)
        self.level.setToolTip("Board level for the 3D view and the comparison: 1 = full Max tilt and tilt speed, "
                              "0 = the curriculum's first level (training starts there)")
        self.level.valueChanged.connect(lambda _v: self._view_changed())
        self.level_lbl = QtWidgets.QLabel("")
        self.level_lbl.setObjectName("muted")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.level)
        row.addWidget(self.level_lbl, 1)
        f.addRow("Board level", row)
        self.same = QtWidgets.QCheckBox("Same board motion every episode")
        self.same.setToolTip("Every episode in the 3D view replays the same board motion (seed below), so two "
                             "controllers can be compared by eye")
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(1)
        self.same.toggled.connect(lambda _on: self._view_changed())
        self.seed.valueChanged.connect(lambda _v: self._view_changed() if self.same.isChecked() else None)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.same, 1)
        row.addWidget(QtWidgets.QLabel("seed"))
        row.addWidget(self.seed)
        f.addRow(row)
        self.episodes = QtWidgets.QSpinBox()
        self.episodes.setRange(1, 100)
        self.episodes.setValue(8)
        self.episodes.setToolTip("Episodes per controller in the comparison (the same board motions for all)")
        b = QtWidgets.QPushButton("Compare controllers…")
        b.setObjectName("important")
        b.setToolTip("Runs every controller (no controller, wheels held, hand-written, untrained network, every "
                     "trained network of this project, the file above) on the same board motions and shows "
                     "survival, falls and distance side by side")
        b.clicked.connect(self.compare)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(b, 1)
        row.addWidget(QtWidgets.QLabel("episodes"))
        row.addWidget(self.episodes)
        f.addRow(row)
        self._update_level_label()
        return g

    def _train_group(self) -> QtWidgets.QGroupBox:
        mw, tc, hb = self.mw, self.mw.cfg.training, self.mw.cfg.head_board
        g = QtWidgets.QGroupBox("Training")
        g.setProperty("trainingRole", True)
        f = QtWidgets.QFormLayout(g)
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
        self.warm = QtWidgets.QCheckBox("First imitate the hand-written controller (warm start), then PPO")
        self.warm.setChecked(tc.warm_start == "bc_classical")
        self.warm.setToolTip("On: training first copies the hand-written controller (about a minute), then PPO "
                             "improves on it. Off: PPO from random weights - on this task that did not learn in "
                             "1 million steps (exploration throws the head around the board).")
        self.warm.toggled.connect(lambda on: self._set_training("warm_start", "bc_classical" if on else "none"))
        f.addRow(self.warm)
        self.curr = QtWidgets.QCheckBox("Start gentle (curriculum)")
        self.curr.setChecked(bool(tc.curriculum))
        self.curr.setToolTip("On: training starts with a smaller, slower board tilt and raises it each time the "
                             "head survives most episodes. Off: the full Max tilt from the first step.")
        self.curr.toggled.connect(lambda on: (self._set_training("curriculum", bool(on)), self._update_level_label()))
        self.start = QtWidgets.QDoubleSpinBox()
        self.start.setRange(0.0, 100.0)
        self.start.setSingleStep(10.0)
        self.start.setDecimals(0)
        self.start.setSuffix(" % of max tilt")
        self.start.setValue(100.0 * float(hb.curriculum_start_frac))
        self.start.valueChanged.connect(lambda val: (self._set("curriculum_start_frac", val / 100.0),
                                                     self._update_level_label()))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.curr)
        row.addWidget(self.start, 1)
        f.addRow(row)
        self.curr_lbl = QtWidgets.QLabel("")
        self.curr_lbl.setObjectName("muted")
        self.curr_lbl.setWordWrap(True)
        f.addRow(self.curr_lbl)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("▶ Train new (PPO)")
        b.setObjectName("accent")
        b.clicked.connect(self.train)
        row.addWidget(b)
        b2 = QtWidgets.QPushButton("Stop training")
        b2.clicked.connect(mw.stop_training)
        row.addWidget(b2)
        f.addRow(row)
        return g

    def _set(self, attr, val):
        cur = getattr(self.mw.cfg.head_board, attr)
        setattr(self.mw.cfg.head_board, attr, int(round(val)) if isinstance(cur, int) else float(val))
        self.mw.mark_dirty()
        self._update_limits()
        if hasattr(self, "level_lbl"):
            self._update_level_label()
        if self.mw.cfg.model_type == "head_board" and attr in ("board_size_m", "wheel_grip"):
            self.mw.rebuild_sim()

    def _driver_picked(self, _i):
        if self.driver.currentData() == "file" and not self._pick_file():
            self.driver.setCurrentIndex(self.driver.findData("baseline"))
        self._driver_changed()

    def _pick_file(self) -> bool:
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Network to drive the 3D view",
                                                     task_workspace(self.mw.cfg), "ONNX network (*.onnx)")
        if p:
            self.file_path = p
        return bool(p)

    def _driver_changed(self, *_):
        if self.mw.cfg.model_type == "head_board":
            self.mw.rebuild_sim()
        if hasattr(self.mw, "lbl_policy_badge"):
            self.mw.update_viewport_badges()

    def _view_changed(self):
        self._update_level_label()
        if self.mw.cfg.model_type == "head_board":
            self.mw.rebuild_sim()

    def view_seed(self):
        """Seed for every 3D-view episode when 'same board motion' is on, else None (a new motion each time)."""
        return int(self.seed.value()) if self.same.isChecked() else None

    def _update_level_label(self):
        hb, tc = self.mw.cfg.head_board, self.mw.cfg.training
        f0 = float(hb.curriculum_start_frac)
        k = f0 + (1.0 - f0) * float(self.level.value())
        self.level_lbl.setText(f"board up to ±{hb.max_tilt_deg * k:.0f}°, tilt speed σ {hb.rate_sigma_degs * k:.0f}°/s")
        if hasattr(self, "curr_lbl"):
            self.curr_lbl.setText(
                f"Training starts with the board up to <b>±{hb.max_tilt_deg * f0:.0f}°</b> and raises it to "
                f"±{hb.max_tilt_deg:g}° as the head succeeds (Training Progress → curriculum difficulty)."
                if tc.curriculum else
                f"Training uses the full <b>±{hb.max_tilt_deg:g}°</b> from the first step.")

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

    def trained_path(self):
        """The project's trained network (model card), else the workspace's best, else None."""
        p = self.model_path or getattr(self.mw, "trained_model_path", lambda: None)() or \
            os.path.join(task_workspace(self.mw.cfg), "best_policy.onnx")
        return p if p and os.path.isfile(p) else None

    def untrained_path(self):
        """The network training starts from (cold start, same architecture and inputs, 0 steps)."""
        from rl_onnx_cpp_engine import ensure_initial_policy
        p = os.path.join(task_workspace(self.mw.cfg), "initial_policy.onnx")
        return p if os.path.isfile(p) else ensure_initial_policy(self.mw.cfg, force=True)

    def make_controller(self, key: str):
        """A controller by key (see DRIVERS); None when its network is missing."""
        import head_board_env as H
        from rl_onnx_cpp_engine import PolicyRunner
        if key in ("best", "initial", "file"):
            p = {"best": self.trained_path, "initial": self.untrained_path,
                 "file": lambda: self.file_path}[key]()
            if not p or not os.path.isfile(p):
                return None
            r = PolicyRunner(onnx_path=p)
            names, _ = H.obs_spec(self.mw.cfg)
            if list(r.snap.obs_names) != list(names):
                raise ValueError(f"{os.path.basename(p)} is a network for other inputs ({len(r.snap.obs_names)}, "
                                 f"this task has {len(names)}): another task or model")
            return r
        if key == "zero":
            return H.HeldController()
        if key == "raw":
            return H.RawController()
        return H.baseline(self.mw.cfg)

    def controller(self):
        """The policy for the 3D view."""
        import head_board_env as H
        key = self.driver.currentData()
        try:
            c = self.make_controller(key)
        except Exception as e:                       # noqa: BLE001 - a network for another task
            self.mw.log(f"{e} - the hand-written controller drives the 3D view")
            c = None
        if c is None:
            if key in ("best", "file", "initial"):
                self.mw.log("No such network yet - the hand-written controller drives the 3D view")
            c = H.baseline(self.mw.cfg)
        return c

    # ---------------------------------------------------------------- compare
    def compare_runs(self):
        """(label, controller) of everything to compare: no controller, held, hand-written, the untrained network,
        every trained network of this project, the workspace's best and the chosen file."""
        import head_board_env as H
        from model_status import project_models
        from rl_onnx_cpp_engine import PolicyRunner
        mw, cfg = self.mw, self.mw.cfg
        runs = [("No controller (motors off, wheels free)", H.RawController()),
                ("Motors on, wheels held still", H.HeldController()),
                ("Hand-written controller", H.baseline(cfg))]
        names, _ = H.obs_spec(cfg)

        def net(label, path):
            try:
                r = PolicyRunner(onnx_path=path)
            except Exception as e:                   # noqa: BLE001
                mw.log(f"Compare: {label} skipped ({e})")
                return
            if list(r.snap.obs_names) == list(names):
                runs.append((label, r))
            else:
                mw.log(f"Compare: {label} skipped (a network for another task)")
        net("Untrained network (0 steps)", self.untrained_path())
        bc = os.path.join(task_workspace(cfg), "bc_policy.onnx")
        if os.path.isfile(bc):
            net("Imitation only (warm start, before PPO)", bc)
        seen = set()
        for m in sorted(project_models(os.path.abspath(cfg.workspace_dir), mw.project_path, "head_board"),
                        key=lambda m: m.steps):
            if m.onnx:
                seen.add(os.path.realpath(m.onnx))
                net(f"Trained {m.steps:,} steps ({m.name})", m.onnx)
        p = self.trained_path()
        if p and os.path.realpath(p) not in seen:
            net("Trained network (best in the workspace)", p)
        if self.file_path and os.path.isfile(self.file_path):
            net(f"File: {os.path.basename(self.file_path)}", self.file_path)
        return runs

    def compare(self):
        """Every controller on the same board motions: does training make a difference, and how much?"""
        import head_board_env as H
        from PySide6.QtCore import Qt
        cfg = self.mw.cfg.copy()
        runs = self.compare_runs()
        n, level = int(self.episodes.value()), float(self.level.value())
        env = H.HeadBoardEnv(cfg, seed=0, training=False)
        env.set_difficulty(level)
        prog = QtWidgets.QProgressDialog("Running the controllers…", "Cancel", 0, len(runs) * n, self)
        prog.setWindowTitle("Compare controllers")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        rows = []
        for i, (label, pol) in enumerate(runs):
            stats = []
            for ep in range(n):
                prog.setLabelText(f"{label}\nepisode {ep + 1} of {n}")
                prog.setValue(i * n + ep)
                QtWidgets.QApplication.processEvents()
                if prog.wasCanceled():
                    break
                stats.append(H.run_episode(pol, env, 1000 + ep))
            if prog.wasCanceled():
                break
            rows.append((label, H.summarize(stats, cfg)))
        prog.close()
        self.last_compare = rows
        if rows:
            self.compare_dialog = CompareDialog(self, rows, cfg, level, n)
            self.compare_dialog.show()

    def train(self):
        mw = self.mw
        if mw.cfg.model_type != "head_board":
            i = mw.model_combo.findText("Head only on tilting board")
            mw.model_combo.setCurrentIndex(i)
            mw._model_changed(i)
        mw.resume_path = mw.loaded_session_dir = None          # a new network (continue: the card at the top)
        mw.start_training()
        mw.right_tabs.setCurrentWidget(mw.train_plots)


class CompareDialog(QtWidgets.QDialog):
    """Results of 'Compare controllers': one row per controller, the same board motions for all."""

    COLS = [("Survives", lambda r, c: f"{r['mean_survival_s']:.1f} of {c.head_board.episode_s:g} s"),
            ("Falls / off", lambda r, c: f"{r['falls']} of {r['episodes']}"),
            ("Mean distance to target", lambda r, c: f"{100 * r['mean_drift_m']:.1f} cm"),
            ("Distance at the end", lambda r, c: f"{100 * r['final_dist_m']:.1f} cm"),
            ("Climb speed", lambda r, c: f"{100 * r['mean_climb_ms']:+.1f} cm/s"),
            ("Head tilt (max)", lambda r, c: f"{r['mean_max_tilt_deg']:.1f}°"),
            ("Board reached", lambda r, c: f"{r['board_max_deg']:.0f}°"),
            ("Return", lambda r, c: f"{r['mean_return']:.0f}"),
            ("Score", lambda r, c: f"{r['score']:.1f}")]
    # bold = best in that column; only columns that say "better" for this task (a controller that falls at once
    # collects the fewest penalties, so the return is not one of them)
    BEST_BOTH = {"Survives": ("mean_survival_s", max), "Falls / off": ("falls", min), "Score": ("score", max)}
    BEST_TASK = {"hold": {"Mean distance to target": ("mean_drift_m", min),
                          "Distance at the end": ("final_dist_m", min)},
                 "climb": {"Climb speed": ("mean_climb_ms", max)}}

    def __init__(self, parent, rows, cfg, level, n):
        super().__init__(parent)
        self.setWindowTitle("Compare controllers - head on tilting board")
        self.rows, self.cfg = rows, cfg
        v = QtWidgets.QVBoxLayout(self)
        hb = cfg.head_board
        task = "drive uphill" if hb.task == "climb" else (
            "go to the target and hold it" if hb.target_max_m > 0 else "stay at the start")
        k = hb.curriculum_start_frac + (1 - hb.curriculum_start_frac) * level
        lbl = QtWidgets.QLabel(
            f"Task <b>{task}</b>, {n} episodes each with the <b>same board motions</b> (board level {level:.2f}: up "
            f"to ±{hb.max_tilt_deg * k:.0f}°). Best per column in <b>bold</b>. Score = what training uses to pick "
            "its best network (survival, falls, " + ("climb speed)." if hb.task == "climb" else "distance)."))
        lbl.setWordWrap(True)
        v.addWidget(lbl)
        t = QtWidgets.QTableWidget(len(rows), len(self.COLS) + 1)
        t.setHorizontalHeaderLabels(["Controller"] + [c for c, _ in self.COLS])
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        best_cols = {**self.BEST_BOTH, **self.BEST_TASK["climb" if hb.task == "climb" else "hold"]}
        for i, (label, r) in enumerate(rows):
            t.setItem(i, 0, QtWidgets.QTableWidgetItem(label))
            for j, (col, fn) in enumerate(self.COLS):
                it = QtWidgets.QTableWidgetItem(fn(r, cfg))
                if col in best_cols:
                    key, best = best_cols[col]
                    if r[key] == best(rr[key] for _l, rr in rows):
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                t.setItem(i, j + 1, it)
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        self.table = t
        v.addWidget(t, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Save as .csv…")
        b.clicked.connect(lambda: self.save_csv())
        row.addWidget(b)
        row.addStretch(1)
        c = QtWidgets.QPushButton("Close")
        c.clicked.connect(self.accept)
        row.addWidget(c)
        v.addLayout(row)
        w = min(1180, t.horizontalHeader().length() + 40)
        scr = (parent.screen() if parent is not None else None)
        avail = scr.availableGeometry() if scr is not None else None
        h = 140 + 32 * len(rows)
        if avail is not None:
            w, h = min(w, avail.width() - 40), min(h, avail.height() - 60)
        self.resize(max(600, w), h)

    def save_csv(self, path=None):
        import csv
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save comparison", "head_compare.csv", "CSV (*.csv)")
        if not path:
            return
        keys = list(self.rows[0][1])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["controller"] + keys)
            for label, r in self.rows:
                w.writerow([label] + [r[k] for k in keys])


__all__ = ["HeadBoardPanel", "CompareDialog", "physical_limits", "DRIVERS"]
