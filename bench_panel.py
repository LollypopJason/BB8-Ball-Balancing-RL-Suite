"""
bench_panel.py - "Stepper Bench" tab of the desktop app
=======================================================

Bare stepper + encoder bench: configure the setup and a test profile, simulate it, run the *same* profile
on the real motor through ``arduino_stepper_bench.ino`` (live, over USB serial) or import a log, and compare
simulation vs. hardware (speed ratio, latency, missed steps, stall speed, encoder noise). Identified
parameters can be written back into the bench and robot configuration.
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

import arduino_tools as AT
import stepper_bench as SB
from hardware_widgets import UploadDialog, WiringDialog
from config_and_distributions import PLOT_PENS, timestamp


def _fspin(v, lo, hi, step, dec, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


class BenchPanel(QtWidgets.QWidget):
    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self.sim_trace: Optional[Dict[str, np.ndarray]] = None
        self.real_trace: Optional[Dict[str, np.ndarray]] = None
        self.identified: Dict[str, float] = {}
        self.playback: Optional[Dict[str, np.ndarray]] = None
        self.play_k = 0
        self.manual_speed = 0.0
        self.live_running = False
        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel("Bare stepper + encoder on the bench: <b>train a controller for it</b> (below), "
                                 "simulate a test, run the same test on the real motor (Arduino bench sketch) and "
                                 "compare. Select <b>Stepper Bench</b> in the model switcher to see it in 3D.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        v.addWidget(intro)
        from bench_rl_panel import BenchRLGroup
        self.rl_group = BenchRLGroup(self)
        v.addWidget(self.rl_group)
        b = self.mw.cfg.bench
        # ---- setup -----------------------------------------------------------
        g = QtWidgets.QGroupBox("Bench setup")
        f = QtWidgets.QFormLayout(g)
        self.load = QtWidgets.QComboBox()
        for key, text in (("none", "Bare shaft"), ("omniwheel", "58 mm omniwheel"), ("disc", "Disc (custom)")):
            self.load.addItem(text, key)
        self.load.setCurrentIndex(max(0, self.load.findData(b.load)))
        self.load.currentIndexChanged.connect(self._load_changed)
        self.load.setToolTip("What is mounted on the output shaft (sets the load inertia)")
        f.addRow("Load on output shaft", self.load)
        self.omni_mass = self._bind(f, "Omniwheel mass", _fspin(b.omniwheel_mass_g, 1, 1000, 1, 1, "g"),
                                    "omniwheel_mass_g", "Weigh your wheel incl. hub & set screw", rebuild=False)
        self.disc_mass = self._bind(f, "Disc mass", _fspin(b.disc_mass_g, 1, 5000, 5, 1, "g"), "disc_mass_g", "")
        self.disc_d = self._bind(f, "Disc diameter", _fspin(b.disc_diameter_mm, 5, 500, 1, 1, "mm"),
                                 "disc_diameter_mm", "", rebuild=True)
        self.ms = QtWidgets.QComboBox()
        for m in (2, 4, 8, 16):
            self.ms.addItem(f"1/{m}", m)
        self.ms.setCurrentIndex(max(0, self.ms.findData(b.microsteps)))
        self.ms.currentIndexChanged.connect(lambda i: setattr(self.mw.cfg.bench, "microsteps", self.ms.itemData(i)))
        self.ms.setToolTip("TMC2208 microstep setting. The bench sketch sets MS1/MS2 itself to this value.")
        f.addRow("Microsteps", self.ms)
        self._bind(f, "Damping ratio", _fspin(b.damping_ratio, 0.0, 2.0, 0.05, 2), "damping_ratio",
                   "Damping of the rotor oscillation around the rotating field (driver + back-EMF)")
        self._bind(f, "Bearing friction", _fspin(b.coulomb_friction_nm, 0, 0.2, 0.001, 4, "N·m"),
                   "coulomb_friction_nm", "Coulomb friction of bearings / seal")
        self._bind(f, "Detent torque", _fspin(b.detent_torque_nm, 0, 0.2, 0.001, 4, "N·m"), "detent_torque_nm",
                   "Cogging torque felt when turning the unpowered motor by hand")
        self._bind(f, "Extra latency", _fspin(b.latency_s, 0, 0.5, 0.005, 3, "s"), "latency_s",
                   "Delay between command and step output (identified from a real log)")
        from gui_widgets import encoder_combo
        f.addRow("Encoder", encoder_combo(b, self._rebuild_if_bench))
        v.addWidget(g)
        # ---- 3D view: how the bench stands on the desk (visual only) --------------
        g = QtWidgets.QGroupBox("3D view orientation")
        f = QtWidgets.QFormLayout(g)
        self.mount = QtWidgets.QComboBox()
        for key, text in SB.BENCH_MOUNTS.items():
            self.mount.addItem(text, key)
        self.mount.setCurrentIndex(max(0, self.mount.findData(b.mount)))
        self.mount.currentIndexChanged.connect(self._mount_changed)
        self.mount.setToolTip("How the motor sits on the desk in the 3D view. Only changes the picture: the "
                              "rotor is balanced, so gravity does not change the motor simulation.")
        f.addRow("Mount", self.mount)
        self.rot = []
        for axis in ("x", "y", "z"):
            sp = _fspin(getattr(b, f"rotate_{axis}_deg"), -180, 180, 15, 0, "°")
            sp.setWrapping(True)
            self.rot.append(self._bind(f, f"Rotate {axis.upper()}", sp, f"rotate_{axis}_deg",
                                       f"Extra rotation of the whole model about the world {axis.upper()} axis "
                                       f"(applied after the mount). It is put back on the desk automatically.",
                                       rebuild=True))
        btn = QtWidgets.QPushButton("Reset rotation")
        btn.clicked.connect(self._reset_rotation)
        f.addRow("", btn)
        v.addWidget(g)
        # ---- profile ---------------------------------------------------------
        g = QtWidgets.QGroupBox("Test profile")
        f = QtWidgets.QFormLayout(g)
        self.profile = QtWidgets.QComboBox()
        for p in SB.PROFILES:
            self.profile.addItem(p, p)
        self.profile.setCurrentIndex(max(0, self.profile.findData(b.profile)))
        self.profile_help = QtWidgets.QLabel(SB.PROFILE_HELP.get(b.profile, ""))
        self.profile_help.setWordWrap(True)
        self.profile_help.setObjectName("muted")
        self.profile.currentIndexChanged.connect(self._profile_changed)
        f.addRow("Profile", self.profile)
        f.addRow(self.profile_help)
        self._bind(f, "Amplitude (speed)", _fspin(b.amplitude_rads, -150, 150, 1, 2, "rad/s"), "amplitude_rads",
                   "Wheel speed of the profile. 10 rad/s ≈ 95 rpm. Robot max = "
                   f"{self.mw.cfg.robot.stepper_max_speed_rads:g} rad/s")
        self._bind(f, "Duration", _fspin(b.duration_s, 1, 120, 0.5, 1, "s"), "duration_s", "")
        self._bind(f, "Sine frequency", _fspin(b.frequency_hz, 0.05, 20, 0.1, 2, "Hz"), "frequency_hz", "")
        self._bind(f, "Revolutions (move)", _fspin(b.revolutions, 0.25, 200, 1, 2, "rev"), "revolutions", "")
        v.addWidget(g)
        hb = QtWidgets.QHBoxLayout()
        for txt, fn, name in (("▶ Simulate", self.run_sim, "accent"), ("Import real log…", self.import_log, ""),
                              ("Save last run (.csv)…", self.save_log, "")):
            bt = QtWidgets.QPushButton(txt)
            if name:
                bt.setObjectName(name)
            bt.clicked.connect(fn)
            hb.addWidget(bt)
        v.addLayout(hb)
        # ---- hardware --------------------------------------------------------
        g = QtWidgets.QGroupBox("Hardware (arduino_stepper_bench.ino over USB)")
        gl = QtWidgets.QGridLayout(g)
        self.port = QtWidgets.QComboBox()
        self.port.setEditable(True)
        self.port.setToolTip("Serial port of the Arduino (COM3 on Windows, /dev/ttyACM0 or /dev/ttyUSB0 on Linux). "
                             "No hardware? Run tools/fake_bench_arduino.py and enter the port it prints.")
        self._refresh_ports()
        if b.serial_port:
            self.port.setCurrentText(b.serial_port)
        bt = QtWidgets.QPushButton("↻")
        bt.setFixedWidth(30)
        bt.setToolTip("Refresh the port list")
        bt.clicked.connect(self._refresh_ports)
        self.btn_connect = QtWidgets.QPushButton("Connect")
        self.btn_connect.setObjectName("important")
        self.btn_connect.clicked.connect(self.toggle_connect)
        gl.addWidget(QtWidgets.QLabel("Port"), 0, 0)
        gl.addWidget(self.port, 0, 1)
        gl.addWidget(bt, 0, 2)
        gl.addWidget(self.btn_connect, 0, 3)
        helpers = QtWidgets.QHBoxLayout()
        for text, tip, fn in (("Auto-detect", "Find the Arduino running the bench sketch and connect", self.auto_detect),
                              ("Upload sketch…", "Compile and upload arduino_stepper_bench.ino with arduino-cli",
                               self.upload_sketch),
                              ("Wiring diagram…", "How to connect Arduino, TMC2208, AS5600, motor and supply",
                               lambda: WiringDialog(self, "bench").exec())):
            b_ = QtWidgets.QPushButton(text)
            b_.setToolTip(tip)
            b_.clicked.connect(fn)
            helpers.addWidget(b_)
        gl.addLayout(helpers, 1, 0, 1, 4)
        self.hw_status = QtWidgets.QLabel("Not connected")
        self.hw_status.setObjectName("muted")
        self.hw_status.setWordWrap(True)
        gl.addWidget(self.hw_status, 2, 0, 1, 4)
        self.btn_run_hw = QtWidgets.QPushButton("▶ Run profile on hardware")
        self.btn_run_hw.setObjectName("accent")
        self.btn_run_hw.clicked.connect(self.run_hardware)
        gl.addWidget(self.btn_run_hw, 3, 0, 1, 4)
        self.manual = QtWidgets.QSlider(Qt.Horizontal)
        self.manual.setRange(-450, 450)
        self.manual_lbl = QtWidgets.QLabel("0.0 rad/s")
        self.manual.valueChanged.connect(self._manual_changed)
        gl.addWidget(QtWidgets.QLabel("Manual speed"), 4, 0)
        gl.addWidget(self.manual, 4, 1, 1, 2)
        gl.addWidget(self.manual_lbl, 4, 3)
        stop = QtWidgets.QPushButton("■ Stop motor")
        stop.setObjectName("danger")
        stop.clicked.connect(self.stop_motor)
        gl.addWidget(stop, 5, 0, 1, 4)
        v.addWidget(g)
        # ---- results ---------------------------------------------------------
        g = QtWidgets.QGroupBox("Results: command vs. simulation vs. hardware")
        gl = QtWidgets.QVBoxLayout(g)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setMinimumHeight(330)
        self.p_speed = self.glw.addPlot(row=0, col=0)
        self.p_speed.setTitle("Encoder speed [rad/s]", size="9pt")
        self.p_speed.addLegend(offset=(-5, 5), labelTextSize="7pt")
        self.p_speed.showGrid(x=True, y=True, alpha=0.25)
        self.p_err = self.glw.addPlot(row=1, col=0)
        self.p_err.setTitle("Position error = commanded − encoder [full steps]", size="9pt")
        self.p_err.showGrid(x=True, y=True, alpha=0.25)
        self.p_err.setXLink(self.p_speed)
        self.c_cmd = self.p_speed.plot([], [], pen=pg.mkPen("#aaaaaa", width=1.5, style=Qt.DashLine), name="command")
        self.c_sim = self.p_speed.plot([], [], pen=pg.mkPen(PLOT_PENS[1], width=1.6), name="simulation")
        self.c_real = self.p_speed.plot([], [], pen=pg.mkPen(PLOT_PENS[0], width=1.6), name="hardware")
        self.e_sim = self.p_err.plot([], [], pen=pg.mkPen(PLOT_PENS[1], width=1.4))
        self.e_real = self.p_err.plot([], [], pen=pg.mkPen(PLOT_PENS[0], width=1.4))
        gl.addWidget(self.glw)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Quantity", "Simulation", "Hardware", "Verdict"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(220)
        gl.addWidget(self.table)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        gl.addWidget(self.summary)
        self.btn_apply = QtWidgets.QPushButton("Apply identified parameters to the simulator")
        self.btn_apply.setObjectName("important")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self.apply_identified)
        gl.addWidget(self.btn_apply)
        v.addWidget(g)
        v.addStretch(1)
        self.live_timer = QtCore.QTimer(self, interval=50, timeout=self._poll_live)
        self._load_changed(self.load.currentIndex(), rebuild=False)
        self._update_hw_buttons()

    # ------------------------------------------------------------------ helpers
    def _bind(self, form, label, widget, attr, tip, rebuild=False):
        widget.valueChanged.connect(lambda val: (setattr(self.mw.cfg.bench, attr, val),
                                                 self._rebuild_if_bench() if rebuild else None))
        if tip:
            widget.setToolTip(tip)
        form.addRow(label, widget)
        return widget

    def _rebuild_if_bench(self):
        if self.mw.cfg.model_type == "stepper_bench":
            self.mw.rebuild_sim()

    def _load_changed(self, i, rebuild=True):
        key = self.load.itemData(i)
        self.mw.cfg.bench.load = key
        self.omni_mass.setEnabled(key == "omniwheel")
        self.disc_mass.setEnabled(key == "disc")
        self.disc_d.setEnabled(key == "disc")
        if rebuild:
            self._rebuild_if_bench()

    def _mount_changed(self, i):
        self.mw.cfg.bench.mount = self.mount.itemData(i)
        self._rebuild_if_bench()

    def _reset_rotation(self):
        for sp in self.rot:
            sp.blockSignals(True)
            sp.setValue(0.0)
            sp.blockSignals(False)
        b = self.mw.cfg.bench
        b.rotate_x_deg = b.rotate_y_deg = b.rotate_z_deg = 0.0
        self._rebuild_if_bench()

    def _profile_changed(self, i):
        p = self.profile.itemData(i)
        self.mw.cfg.bench.profile = p
        self.profile_help.setText(SB.PROFILE_HELP.get(p, ""))

    def _refresh_ports(self):
        cur = self.current_port() if self.port.count() or self.port.currentText() else ""
        self.port.clear()
        for pi in AT.list_serial_ports():          # likely Arduinos first, labelled with the board / chip
            self.port.addItem(pi.label, pi.device)
            self.port.setItemData(self.port.count() - 1, pi.description, Qt.ToolTipRole)
        i = self.port.findData(cur) if cur else -1
        if i >= 0:
            self.port.setCurrentIndex(i)
        elif cur:
            self.port.setEditText(cur)

    def current_port(self) -> str:
        """Device name of the selected / typed port (the list shows 'COM3  -  Arduino Uno')."""
        txt = self.port.currentText().strip()
        i = self.port.currentIndex()
        if i >= 0 and self.port.itemText(i) == txt and self.port.itemData(i):
            return self.port.itemData(i)
        return txt.split()[0] if txt else ""

    def auto_detect(self):
        if self.link is not None:
            self.toggle_connect()
        self._refresh_ports()
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            def status(t):
                self.hw_status.setText(t)
                QtWidgets.QApplication.processEvents()
            port, link = AT.auto_connect(lambda dev: SB.BenchSerial(dev, self.mw.cfg.bench.baud, handshake_s=2.5),
                                         log=status)
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.hw_status.setText("No bench Arduino found")
            self.mw.error(e, "searching for the Arduino")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.mw.bench_link = link
        i = self.port.findData(port)
        if i >= 0:
            self.port.setCurrentIndex(i)
        else:
            self.port.setEditText(port)
        self._connected(port)

    def upload_sketch(self):
        if self.link is not None:          # the sketch upload needs the port
            self.toggle_connect()
        dlg = UploadDialog(self, self.current_port(), on_error=self.mw.error)
        dlg.exec()
        self._refresh_ports()

    @property
    def link(self) -> Optional[SB.BenchSerial]:
        return getattr(self.mw, "bench_link", None)

    def _update_hw_buttons(self):
        on = self.link is not None
        self.btn_connect.setText("Disconnect" if on else "Connect")
        self.btn_run_hw.setEnabled(on and not self.live_running)

    # -------------------------------------------------------------- simulation
    def run_sim(self):
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.sim_trace = SB.simulate(self.mw.cfg)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.real_trace = None
        self._plot()
        self._report()
        self._start_playback(self.sim_trace)
        a = SB.analyze(self.sim_trace, self.mw.cfg)
        self.mw.log(f"Bench simulation '{self.mw.cfg.bench.profile}': speed ratio {a['speed_ratio']:.3f}, "
                    f"max lag {a['max_lag_full_steps']:.2f} full steps, lost sync: {a['lost_sync']}")

    def _start_playback(self, tr):
        if self.mw.cfg.model_type == "stepper_bench":
            self.playback, self.play_k = tr, 0
            self.mw.recorder.clear()

    # ---------------------------------------------------------------- hardware
    def toggle_connect(self):
        if self.link is not None:
            self.live_timer.stop()
            self.link.close()
            self.mw.bench_link = None
            self.hw_status.setText("Disconnected")
            self.live_running = False
            self._update_hw_buttons()
            return
        port = self.current_port()
        if not port:
            QtWidgets.QMessageBox.information(self, "Bench", "Choose or type the serial port of the bench Arduino.")
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.mw.bench_link = SB.BenchSerial(port, self.mw.cfg.bench.baud)
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.mw.error(e, f"connecting to {port}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._connected(port)

    def _connected(self, port: str):
        self.mw.cfg.bench.serial_port = port
        msgs = "; ".join(self.link.messages[-2:])
        self.hw_status.setText(f"Connected: {self.link.version}" + (f" — {msgs}" if msgs else ""))
        self.mw.log(f"Bench connected on {port}: {self.link.version}")
        self.live_timer.start()
        self._update_hw_buttons()

    def run_hardware(self):
        if self.link is None:
            return
        b = self.mw.cfg.bench
        self.manual.blockSignals(True)
        self.manual.setValue(0)
        self.manual.blockSignals(False)
        self.manual_speed = 0.0
        self.sim_trace = SB.simulate(self.mw.cfg)
        self.real_trace = None
        self.live_samples: List[dict] = []
        self.live_running = True
        self.link.run_profile(b)
        self.hw_status.setText(f"Running '{b.profile}' on the motor… ({SB.profile_duration(b):.1f} s)")
        self.playback = None
        self.mw.recorder.clear()
        self._plot()
        self._update_hw_buttons()

    def _manual_changed(self, val):
        self.manual_speed = val / 10.0
        self.manual_lbl.setText(f"{self.manual_speed:.1f} rad/s")
        self.playback = None
        if self.link is not None and not self.live_running:
            self.live_samples = []
            self.link.velocity(self.manual_speed)

    def stop_motor(self):
        self.manual.setValue(0)
        self.manual_speed = 0.0
        self.playback = None
        if self.link is not None:
            self.link.stop()
        self.live_running = False
        self._update_hw_buttons()

    def _poll_live(self):
        link = self.link
        if link is None:
            return
        new = link.new_samples()
        if new:
            if not hasattr(self, "live_samples"):
                self.live_samples = []
            self.live_samples.extend(new)
            if self.mw.cfg.model_type == "stepper_bench" and isinstance(self.mw.sim, SB.StepperBenchSim):
                tr = SB.trace_from_samples(self.live_samples[-400:], self.mw.cfg) if len(self.live_samples) > 2 else None
                if tr is not None:   # the 3D shaft mirrors the REAL encoder
                    raw = new[-1]["enc_raw"]
                    self.mw.sim.set_angle(tr["encoder_sign"] * raw * 2 * math.pi / 2 ** self.mw.cfg.bench.encoder_bits)
            if self.live_running and len(self.live_samples) > 2:
                self.real_trace = SB.trace_from_samples(self.live_samples, self.mw.cfg)
                self._plot()
            mags = {s["magnet"] for s in new}
            if mags != {1}:
                self.hw_status.setText("⚠ AS5600 magnet " + {0: "NOT detected", 2: "too weak (too far)",
                                                            3: "too strong (too close)"}.get(max(mags), "?"))
        if self.live_running and link.ended:
            self.live_running = False
            self._finish_hardware_run()
        if link.messages:
            for m in link.messages:
                self.mw.log(f"Bench: {m}")
            link.messages.clear()

    def _finish_hardware_run(self):
        samples = getattr(self, "live_samples", [])
        if len(samples) < 10:
            self.hw_status.setText("Run ended without data")
            self._update_hw_buttons()
            return
        self.real_trace = SB.trace_from_samples(samples, self.mw.cfg)
        # simulate exactly the command series the hardware received
        self.sim_trace = SB.simulate(self.mw.cfg, profile=self.real_trace["cmd_rads"])
        out = os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "telemetry",
                           f"bench_{self.mw.cfg.bench.profile}_{timestamp()}.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        SB.save_trace_csv(self.real_trace, out)
        self.hw_status.setText(f"Run finished: {len(samples)} samples, saved to {out}")
        self.mw.log(f"Bench hardware run saved -> {out}")
        self._plot()
        self._report()
        self._update_hw_buttons()

    # ------------------------------------------------------------------ import
    def import_log(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Bench log", os.path.abspath(self.mw.cfg.workspace_dir),
                                                     "Bench CSV (*.csv)")
        if not p:
            return
        try:
            self.real_trace = SB.load_trace_csv(p, self.mw.cfg)
        except Exception as e:
            self.mw.error(e, "importing the bench log")
            return
        self.sim_trace = SB.simulate(self.mw.cfg, profile=self.real_trace["cmd_rads"])
        self.mw.log(f"Bench log imported: {p}")
        self._plot()
        self._report()

    def save_log(self):
        tr = self.real_trace or self.sim_trace
        if tr is None:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save bench run", f"bench_{timestamp()}.csv", "CSV (*.csv)")
        if p:
            SB.save_trace_csv(tr, p)
            self.mw.log(f"Bench run saved -> {p}")

    # ----------------------------------------------------------------- results
    def _plot(self):
        for c in (self.c_cmd, self.c_sim, self.c_real, self.e_sim, self.e_real):
            c.setData([], [])
        ref = self.real_trace if self.real_trace is not None else self.sim_trace
        if ref is not None:
            self.c_cmd.setData(ref["t"], ref["cmd_rads"])
        if self.sim_trace is not None:
            self.c_sim.setData(self.sim_trace["t"], self.sim_trace["enc_vel"])
            self.e_sim.setData(self.sim_trace["t"], self.sim_trace["lag_steps"])
        if self.real_trace is not None:
            self.c_real.setData(self.real_trace["t"], self.real_trace["enc_vel"])
            self.e_real.setData(self.real_trace["t"], self.real_trace["lag_steps"])

    def _report(self):
        cfg = self.mw.cfg
        sim = SB.analyze(self.sim_trace, cfg) if self.sim_trace is not None else {}
        real = SB.analyze(self.real_trace, cfg) if self.real_trace is not None else None
        rows = SB.compare(sim, real or {})
        self.table.setRowCount(len(rows))
        fmt = lambda v: "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else \
            (str(v) if isinstance(v, (bool, np.bool_)) else f"{v:.4g}")
        for i, r in enumerate(rows):
            verdict = "—" if r["ok"] is None or real is None else ("PASS" if r["ok"] else "CHECK")
            for j, val in enumerate((r["label"], fmt(r["sim"]), fmt(r["real"]) if real else "—", verdict)):
                it = QtWidgets.QTableWidgetItem(val)
                if j == 3 and verdict != "—":
                    it.setForeground(QtGui.QColor("#3ccf7e" if r["ok"] else "#e5484d"))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        if real is None:
            self.summary.setText("Simulation only. Run the same profile on the hardware or import a log to compare.")
            self.btn_apply.setEnabled(False)
            return
        self.identified = SB.identify(real, cfg, self.real_trace)
        notes = []
        if self.real_trace.get("encoder_sign", 1) < 0:
            notes.append("Encoder counts the opposite way to the motor direction (handled automatically; for the "
                         "robot set encoder_direction_sign = -1 for this motor).")
        r = real.get("speed_ratio", float("nan"))
        if np.isfinite(r) and abs(r - 1) > 0.05:
            notes.append(f"Speed ratio {r:.2f}: the driver's microstep setting differs from 1/{cfg.bench.microsteps} "
                         f"(check MS1/MS2 wiring) or steps are being lost.")
        if real.get("lost_sync") and not sim.get("lost_sync"):
            notes.append(f"The real motor lost steps (from {real['stall_speed_rads']:.1f} rad/s) where the simulation "
                         f"did not: supply voltage, motor current (TMC2208 VREF) or load torque are worse than "
                         f"modelled - or lower the profile amplitude.")
        dl = real.get("latency_s", float("nan")) - sim.get("latency_s", float("nan"))
        if np.isfinite(dl) and dl > 0.015:
            notes.append(f"The hardware reacts {dl * 1000:.0f} ms later than the simulation (USB/driver/firmware "
                         f"delay) - 'Apply' adds it to the simulator and to the robot's latency randomisation.")
        if not any(r["ok"] is False for r in rows) and not notes:
            notes.append("Hardware and simulation agree within tolerance.")
        elif not notes:
            notes.append("Some quantities differ - see the CHECK rows.")
        self.summary.setText(" ".join(notes))
        self.btn_apply.setEnabled(bool(self.identified))

    def apply_identified(self):
        changes = SB.apply_identified(self.mw.cfg, self.identified)
        if changes:
            self.mw.config_applied_externally("\n".join(changes))
            QtWidgets.QMessageBox.information(self, "Applied", "\n".join(changes))

    # ------------------------------------------------------------ viewport tick
    def tick(self, sim: "SB.StepperBenchSim") -> Dict[str, float]:
        """Called by the main window's simulation loop (100 Hz) when the bench model is active."""
        if self.playback is not None:
            tr = self.playback
            k = self.play_k
            if k >= len(tr["t"]):
                self.playback = None
                return {}
            self.play_k += 1
            sim.motor.t = float(tr["t"][k])
            sim.set_angle(float(tr["theta"][k]) if "theta" in tr else float(tr["enc_pos"][k]))
            if tr.get("marker") is not None:
                sim.set_marker(tr["marker"][k])
            return {"cmd_rads": float(tr["cmd_rads"][k]), "enc_vel_rads": float(tr["enc_vel"][k]),
                    "motor_torque_nm": float(tr["torque"][k]) if "torque" in tr else 0.0,
                    "lag_full_steps": float(tr["lag_steps"][k])}
        if self.link is not None:
            return {}            # the real encoder drives the 3D view (see _poll_live)
        s = sim.step(self.manual_speed)
        return {"cmd_rads": s["cmd_rads"], "enc_vel_rads": s["enc_vel"], "motor_torque_nm": s["torque"],
                "lag_full_steps": s["lag_steps"]}
