"""'Train this bench (reinforcement learning)' section of the Stepper Bench tab.

Pick a task, press Train (PPO runs in the normal training worker, plots in 'Training Progress'), then test the
trained network in simulation against two hand-written controllers, watch it in 3D (green ball = target) and run
it closed-loop on the real bench through the Arduino sketch.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

import bench_rl_env as B
import stepper_bench as SB
from config_and_distributions import PLOT_PENS, task_workspace

POLICIES = [("best", "Trained network (best_policy.onnx)"), ("ramp", "Hand-tuned ramp controller"),
            ("naive", "Naive: send the goal directly")]


class BenchRLGroup(QtWidgets.QGroupBox):
    def __init__(self, panel):
        super().__init__("Train this bench (reinforcement learning)")
        self.panel, self.mw = panel, panel.mw
        self.hw_run: Optional[B.HardwarePolicyRun] = None
        rl = self.mw.cfg.bench_rl
        v = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(
            "A small neural network (PPO) learns to drive this motor without losing steps: it must ramp the speed "
            "up and down because a jump stalls the stepper. Training randomises load, supply, friction and latency, "
            "so the result works on a bench it has never seen exactly. Results go to "
            "<i>workspace/stepper_bench_rl/</i> and never overwrite the robot's policy.")
        info.setWordWrap(True)
        info.setObjectName("muted")
        v.addWidget(info)
        f = QtWidgets.QFormLayout()
        self.task = QtWidgets.QComboBox()
        self.task.addItem("Turn to target angles (position)", "position")
        self.task.addItem("Follow speed references (speed)", "speed")
        self.task.setCurrentIndex(max(0, self.task.findData(rl.task)))
        self.task.currentIndexChanged.connect(lambda i: setattr(self.mw.cfg.bench_rl, "task", self.task.itemData(i)))
        f.addRow("Task", self.task)
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(20_000, 50_000_000)
        self.steps.setSingleStep(100_000)
        self.steps.setValue(int(self.mw.cfg.training.total_timesteps))
        self.steps.valueChanged.connect(lambda n: setattr(self.mw.cfg.training, "total_timesteps", int(n)))
        self.steps.setToolTip("~1 million steps (a few minutes on 4-8 cores) already beats the hand-tuned ramp. "
                              "Shared with Network & Training -> total timesteps.")
        f.addRow("Training steps", self.steps)
        # what the real motor can follow: measure it on the Jetson with  bench_policy_runner --mode test-limits
        lim_tip = ("Measure your motor on the Jetson: sudo ./bench_policy_runner --mode test-limits. It prints the "
                   "values to put here. A network trained with more than the motor can follow accelerates too hard "
                   "on the real bench and loses steps (stall).")
        for label, attr, lo, hi, stepv, unit, tip in (
                ("Max speed", "max_cmd_rads", 5.0, 120.0, 5.0, "rad/s", "Fastest command the network may give. "),
                ("Max acceleration", "max_step_rads", 50.0, 6000.0, 50.0, "rad/s²",
                 "How aggressively the network may change the motor speed. Stored per control tick "
                 "(this ÷ 100 Hz = rad/s per tick). Lower = gentler, slower moves, fewer lost steps. "),
                ("Weakest motor", "voltage_scale_min", 0.2, 1.0, 0.05, "× torque",
                 "Training also uses motors this much weaker than the model (supply / driver current headroom). "
                 "Lower = more careful network. ")):
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(stepv)
            sp.setDecimals(2 if attr == "voltage_scale_min" else 1)
            sp.setSuffix(" " + unit)
            per_tick = attr == "max_step_rads"            # shown as an acceleration [rad/s^2]
            hz = float(self.mw.cfg.bench.control_hz)
            sp.setDecimals(0 if per_tick else sp.decimals())
            sp.setValue(float(getattr(rl, attr)) * (hz if per_tick else 1.0))
            sp.setToolTip(tip + lim_tip)
            sp.valueChanged.connect(lambda val, a=attr, k=(1.0 / hz if per_tick else 1.0):
                                    setattr(self.mw.cfg.bench_rl, a, float(val) * k))
            f.addRow(label, sp)
        v.addLayout(f)
        row = QtWidgets.QHBoxLayout()
        self.btn_train = QtWidgets.QPushButton("▶ Train (PPO)")
        self.btn_train.setObjectName("accent")
        self.btn_train.clicked.connect(self.train)
        self.btn_stop = QtWidgets.QPushButton("■ Stop training")
        self.btn_stop.setObjectName("important")
        self.btn_stop.clicked.connect(self.mw.stop_training)
        row.addWidget(self.btn_train)
        row.addWidget(self.btn_stop)
        kit = QtWidgets.QPushButton("Export kit for your own PPO…")
        kit.setToolTip("stepper_bench.xml + the environment + PPO from scratch + Stable-Baselines3 script (.zip)")
        kit.clicked.connect(self.mw.export_bench_kit)
        v.addLayout(row)
        row = QtWidgets.QHBoxLayout()                     # exports on their own row: fits the dock width
        row.addWidget(kit)
        jc = QtWidgets.QPushButton("Export for the Jetson (C)…")
        jc.setToolTip("The trained network as plain C + a JETGPIO program that runs it closed loop on the Jetson Nano "
                      "(TMC2208 STEP/DIR + AS5600)")
        jc.clicked.connect(self.mw.export_bench_jetson_c)
        row.addWidget(jc)
        v.addLayout(row)
        # ---- test
        f = QtWidgets.QFormLayout()
        self.policy = QtWidgets.QComboBox()
        for key, text in POLICIES:
            self.policy.addItem(text, key)
        f.addRow("Controller", self.policy)
        self.difficulty = QtWidgets.QDoubleSpinBox()
        self.difficulty.setRange(0, 1)
        self.difficulty.setSingleStep(0.25)
        self.difficulty.setValue(1.0)
        self.difficulty.setToolTip("0 = the bench exactly as configured above, 1 = random load / supply / friction / "
                                   "latency from the full training range")
        f.addRow("Randomisation", self.difficulty)
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(1)
        f.addRow("Episode seed", self.seed)
        v.addLayout(f)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Simulate episode")
        b1.setObjectName("important")
        b1.clicked.connect(self.simulate)
        b2 = QtWidgets.QPushButton("Compare all three")
        b2.clicked.connect(self.compare)
        self.btn_hw = QtWidgets.QPushButton("Run on the real bench")
        self.btn_hw.setObjectName("important")
        self.btn_hw.setToolTip("Closed loop through the Arduino: encoder -> network (on this PC) -> speed command, "
                               "100 times per second. Connect the bench in 'Hardware' first.")
        self.btn_hw.clicked.connect(self.run_hardware)
        for b in (b1, b2, self.btn_hw):
            row.addWidget(b)
        v.addLayout(row)
        self.result = QtWidgets.QLabel("")
        self.result.setWordWrap(True)
        v.addWidget(self.result)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Controller", "Stalls", "Tracking error (rms)", "Score"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(130)
        self.table.hide()
        v.addWidget(self.table)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setMinimumHeight(220)
        self.p_goal = self.glw.addPlot(row=0, col=0)
        self.p_goal.addLegend(offset=(5, 5))
        self.c_goal = self.p_goal.plot([], [], pen=pg.mkPen(PLOT_PENS[2], width=1.6, style=Qt.DashLine), name="goal")
        self.c_out = self.p_goal.plot([], [], pen=pg.mkPen(PLOT_PENS[0], width=1.6), name="shaft")
        self.p_cmd = self.glw.addPlot(row=1, col=0, title="Speed command [rad/s]")
        self.c_cmd = self.p_cmd.plot([], [], pen=pg.mkPen(PLOT_PENS[1], width=1.4))
        self.p_cmd.setXLink(self.p_goal)
        v.addWidget(self.glw)
        self.timer = QtCore.QTimer(self, interval=50, timeout=self._poll_hw)

    # ------------------------------------------------------------------ helpers
    def _controller(self, key: str):
        cfg = self.mw.cfg
        if key == "ramp":
            return B.RampController(cfg)
        if key == "naive":
            return B.NaiveController(cfg)
        path = getattr(self, "model_path", None) or os.path.join(task_workspace(cfg), "best_policy.onnx")
        if not os.path.isfile(path):
            raise FileNotFoundError(2, "No trained bench network yet - press 'Train (PPO)' first", path)
        from rl_onnx_cpp_engine import PolicyRunner
        runner = PolicyRunner(onnx_path=path)
        names, _ = B.obs_spec(cfg)
        if runner.snap.obs_names != names:
            raise ValueError(f"the trained network is for the other task (inputs {runner.snap.obs_names}); train "
                             f"the '{cfg.bench_rl.task}' task or switch the task back")
        return runner

    def _plot(self, t, goal, out, cmd):
        speed = self.mw.cfg.bench_rl.task == "speed"
        self.p_goal.setTitle("Shaft speed [rad/s]" if speed else "Shaft angle [turns]")
        k = 1.0 if speed else 1.0 / (2 * math.pi)
        self.c_goal.setData(t, np.asarray(goal) * k)
        self.c_out.setData(t, np.asarray(out) * k)
        self.c_cmd.setData(t, cmd)

    # ------------------------------------------------------------------ actions
    def train(self):
        mw = self.mw
        if mw.cfg.model_type != "stepper_bench":
            i = mw.model_combo.findText("Stepper Bench (motor + encoder)")
            mw.model_combo.setCurrentIndex(i)
            mw._model_changed(i)
        mw.start_training()
        mw.right_tabs.setCurrentWidget(mw.train_plots)

    def simulate(self):
        try:
            pol = self._controller(self.policy.currentData())
        except Exception as e:
            self.mw.error(e, "loading the bench controller")
            return
        cfg = self.mw.cfg
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ep = B.run_episode(pol, cfg, seed=self.seed.value(), difficulty=self.difficulty.value(), record=True)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        tr, st, par = ep["trace"], ep["stats"], ep["params"]
        speed = cfg.bench_rl.task == "speed"
        self._plot(tr[:, 0], tr[:, 1], tr[:, 3] if speed else tr[:, 2], tr[:, 4])
        unit = B.error_unit(cfg)
        self.result.setText(
            f"<b>{self.policy.currentText()}</b>: {'<span style=color:#e5484d>STALLED</span> after ' if st['fallen'] else 'no stall, '}"
            f"{st['survival_s']:.1f} s, tracking error {st['rms_error']:.1f} {unit} rms. Bench this episode: load "
            f"x{par['load_scale']:.1f}, supply x{par['voltage_scale']:.2f}, latency {par['latency_s'] * 1000:.0f} ms.")
        self._playback(tr, speed)

    def _playback(self, tr, speed: bool):
        """Replay the episode in the 3D view (green ball = target angle)."""
        p = self.panel
        sim = self.mw.sim
        if not isinstance(sim, SB.StepperBenchSim):
            return
        marker = None
        if not speed:
            marker = np.array([SB.marker_world_pos(sim.model, sim.data, g) for g in tr[:, 1]])
        p.playback = {"t": tr[:, 0], "theta": tr[:, 6], "cmd_rads": tr[:, 4], "enc_vel": tr[:, 3],
                      "lag_steps": np.zeros(len(tr)), "marker": marker}
        p.play_k = 0
        self.mw.recorder.clear()
        if not self.mw.sim_running:
            self.mw.toggle_sim()

    def compare(self):
        cfg = self.mw.cfg
        rows = []
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for key, text in POLICIES:
                try:
                    pol = self._controller(key)
                except Exception as e:
                    rows.append((text, "-", str(e).split(" - ")[0], "-"))
                    continue
                ev = B.evaluate(pol, cfg, episodes=8, seed=self.seed.value(), difficulty=self.difficulty.value())
                rows.append((text, f"{ev['falls']}/8", f"{ev['rms_error']:.1f} {ev['error_unit']}", f"{ev['score']:.1f}"))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, val in enumerate(r):
                self.table.setItem(i, j, QtWidgets.QTableWidgetItem(val))
        self.table.resizeColumnsToContents()
        self.table.show()
        self.result.setText("8 random benches each (same seeds for every controller). Higher score = better; "
                            "a stall costs 30 points.")

    # ------------------------------------------------------------------ real bench
    def run_hardware(self):
        if self.hw_run is not None and self.hw_run.running:
            self.hw_run.stop()
            return
        link = self.panel.link
        if link is None:
            QtWidgets.QMessageBox.information(self, "Real bench", "Connect the bench Arduino first (Hardware -> "
                                                                  "Auto-detect or Connect).")
            return
        try:
            pol = self._controller(self.policy.currentData())
        except Exception as e:
            self.mw.error(e, "loading the bench controller")
            return
        if QtWidgets.QMessageBox.question(
                self, "Run on the real bench", f"The motor will turn for {2 * self.mw.cfg.bench_rl.episode_s:.0f} s "
                                               f"(up to {self.mw.cfg.bench_rl.max_cmd_rads:.0f} rad/s). Motor clamped, "
                                               f"wheel free?") != QtWidgets.QMessageBox.Yes:
            return
        self.panel.live_timer.stop()            # this run consumes the encoder samples itself
        self.panel.manual.setValue(0)
        self.hw_run = B.HardwarePolicyRun(link, pol, self.mw.cfg, seed=self.seed.value())
        self.hw_run.start()
        self.btn_hw.setText("■ Stop the real bench")
        self.result.setText("Running on the real bench… (checking the encoder direction first)")
        self.timer.start()

    def _poll_hw(self):
        r = self.hw_run
        if r is None:
            self.timer.stop()
            return
        if r.trace:
            a = np.array(r.trace)
            speed = self.mw.cfg.bench_rl.task == "speed"
            self._plot(a[:, 0], a[:, 1], a[:, 3] if speed else a[:, 2], a[:, 4])
            sim = self.mw.sim
            if isinstance(sim, SB.StepperBenchSim):
                sim.set_angle(float(a[-1, 2]))
                sim.set_marker(None if speed else SB.marker_world_pos(sim.model, sim.data, float(a[-1, 1])))
                self.mw.viewport.render_now()
        if not r.running:
            self.timer.stop()
            self.btn_hw.setText("Run on the real bench")
            self.panel.live_timer.start()
            if r.error_text:
                self.mw.error(RuntimeError(r.error_text), "running the network on the real bench")
                self.result.setText("Stopped: " + r.error_text)
                return
            st = r.stats()
            if st:
                self.result.setText(f"Real bench: {st['seconds']:.1f} s, tracking error {st['rms_error']:.1f} "
                                    f"{B.error_unit(self.mw.cfg)} rms (encoder sign {st['encoder_sign']:+.0f}).")
                self.mw.log(f"Bench RL on hardware: {st}")
