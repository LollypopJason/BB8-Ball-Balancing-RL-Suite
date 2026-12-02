"""'Robot (Jetson)' tab: connect to jetson_agent.py on the robot, upload policies, start / stop runs and tests,
answer prompts, watch live telemetry (mirrored into the 3D view and the main plots) and E-STOP.

Everything goes through robot_link.RobotLink; the agent never runs arbitrary commands.
"""
from __future__ import annotations

import base64
import collections
import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, Signal

import robot_link as RL
from config_and_distributions import PLOT_PENS, timestamp

RUN_MODES = [  # (label, test name or "", controller)
    ("Balance - classical controller", "", "classical"),
    ("Balance - trained RL policy", "", "policy"),
    ("Test: wiring & sign check (interactive)", "signs", ""),
    ("Test: IMU noise & drift (60 s, keep still)", "imu-noise", ""),
    ("Test: encoder count (turn wheels by hand)", "encoder-turns", ""),
    ("Test: motor step response (wheels free)", "motor-step", ""),
    ("Test: transmission ratio (validation rig)", "ratio", ""),
    ("Test: spin in place (head held)", "spin", ""),
    ("Test: drive straight (head held)", "straight", ""),
    ("Test: passive fall time (catch it!)", "fall-time", ""),
    ("Test: stepper bench profile (one motor)", "bench", ""),
]


class RobotPanel(QtWidgets.QWidget):
    resultReceived = Signal(str, dict, str)      # test name, result JSON, saved path
    runFinished = Signal(dict)                    # {"code", "run", "duration_s", "max_tilt_deg", "drift_m", ...}
    connectionChanged = Signal(bool)

    def __init__(self, mw):
        super().__init__()
        self.mw = mw
        self.link: Optional[RL.RobotLink] = None
        self.sim_robot: Optional[dict] = None
        self.running = False
        self.run_stats: Dict[str, float] = {}
        self.hist = collections.deque(maxlen=1500)
        self.settings = QtCore.QSettings("BB8RLSuite", "Studio")
        self._last_status_req = 0.0
        self._build()
        self.timer = QtCore.QTimer(self, interval=50, timeout=self._poll)
        self._update_buttons()

    # ------------------------------------------------------------------ UI
    def _build(self):
        v = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel("Control the real robot from here. On the Jetson run <b>python3 jetson_agent.py</b> "
                                 "(part of the Jetson package) - it prints the robot's address and access key. "
                                 "No robot yet? Start a <b>simulated robot on this PC</b> to rehearse.")
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        v.addWidget(intro)
        # ---- connection
        g = QtWidgets.QGroupBox("Connection")
        f = QtWidgets.QGridLayout(g)
        self.host = QtWidgets.QLineEdit(str(self.settings.value("jetson/host", "")))
        self.host.setPlaceholderText("robot IP address, e.g. 192.168.1.50")
        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(int(self.settings.value("jetson/port", RL.DEFAULT_PORT)))
        self.token = QtWidgets.QLineEdit(str(self.settings.value("jetson/token", "")))
        self.token.setEchoMode(QtWidgets.QLineEdit.Password)
        self.token.setPlaceholderText("access key (agent_token.txt on the robot)")
        self.btn_connect = QtWidgets.QPushButton("Connect")
        self.btn_connect.setObjectName("important")
        self.btn_connect.clicked.connect(self.toggle_connect)
        self.btn_sim = QtWidgets.QPushButton("Simulated robot on this PC")
        self.btn_sim.setToolTip("Runs the robot agent locally with the MuJoCo model instead of hardware (needs the "
                                "Python sources). Everything else works exactly like with the real robot.")
        self.btn_sim.clicked.connect(self.start_sim_robot)
        f.addWidget(QtWidgets.QLabel("Address"), 0, 0)
        f.addWidget(self.host, 0, 1)
        f.addWidget(QtWidgets.QLabel("Port"), 0, 2)
        f.addWidget(self.port, 0, 3)
        f.addWidget(QtWidgets.QLabel("Access key"), 1, 0)
        f.addWidget(self.token, 1, 1, 1, 3)
        f.addWidget(self.btn_connect, 2, 0, 1, 2)
        f.addWidget(self.btn_sim, 2, 2, 1, 2)
        self.status = QtWidgets.QLabel("Not connected")
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        f.addWidget(self.status, 3, 0, 1, 4)
        v.addWidget(g)
        # ---- files
        g = QtWidgets.QGroupBox("Send to the robot")
        h = QtWidgets.QGridLayout(g)
        self.btn_policy = QtWidgets.QPushButton("Send trained policy")
        self.btn_policy.setObjectName("important")
        self.btn_policy.setToolTip("Uploads workspace/best_policy.onnx (+ .json) as policy/best_policy.onnx")
        self.btn_policy.clicked.connect(self.send_policy)
        self.btn_geom = QtWidgets.QPushButton("Send geometry settings")
        self.btn_geom.setToolTip("Writes ball / wheel / zenith / rate / limits from the simulator into "
                                 "robot_hw_config.json on the robot. Wiring fields stay untouched (backup: .bak).")
        self.btn_geom.clicked.connect(self.send_geometry)
        self.btn_log = QtWidgets.QPushButton("Get last run log")
        self.btn_log.clicked.connect(self.fetch_log)
        self.btn_cmp = QtWidgets.QPushButton("Compare log with simulator…")
        self.btn_cmp.setToolTip("Replays the robot's wheel commands in the simulator: how well does the model "
                                "predict this robot? (works offline with any saved run log)")
        self.btn_cmp.clicked.connect(lambda: self.mw.open_replay(getattr(self, "last_log", None)))
        for i, b in enumerate((self.btn_policy, self.btn_geom, self.btn_log, self.btn_cmp)):
            h.addWidget(b, i // 2, i % 2)
        v.addWidget(g)
        # ---- run
        g = QtWidgets.QGroupBox("Run")
        f = QtWidgets.QGridLayout(g)
        self.mode = QtWidgets.QComboBox()
        for label, test, ctrl in RUN_MODES:
            self.mode.addItem(label, (test, ctrl))
        self.seconds = QtWidgets.QDoubleSpinBox()
        self.seconds.setRange(0, 3600)
        self.seconds.setDecimals(0)
        self.seconds.setValue(30)
        self.seconds.setSuffix(" s")
        self.seconds.setSpecialValueText("until Stop / test default")
        self.dry = QtWidgets.QCheckBox("Sensors only - motors never move (dry run)")
        self.keep = QtWidgets.QCheckBox("Keep running if this PC disconnects")
        self.keep.setToolTip("Off (recommended while testing): the robot stops 2 s after the connection drops.")
        self.btn_start = QtWidgets.QPushButton("▶ Start")
        self.btn_start.setObjectName("accent")
        self.btn_start.clicked.connect(self.start_run)
        self.btn_stop = QtWidgets.QPushButton("■ Stop")
        self.btn_stop.setObjectName("important")
        self.btn_stop.clicked.connect(self.stop_run)
        self.btn_estop = QtWidgets.QPushButton("E-STOP")
        self.btn_estop.setMinimumHeight(40)
        self.btn_estop.setObjectName("estop")             # theme colours (stylesheet)
        self.btn_estop.setToolTip("Stops the run immediately and commands zero speed on every motor driver "
                                  "(also: Esc anywhere in the app).")
        self.btn_estop.clicked.connect(self.estop)
        f.addWidget(QtWidgets.QLabel("What"), 0, 0)
        f.addWidget(self.mode, 0, 1, 1, 3)
        f.addWidget(QtWidgets.QLabel("Duration"), 1, 0)
        f.addWidget(self.seconds, 1, 1, 1, 3)
        f.addWidget(self.dry, 2, 0, 1, 4)
        f.addWidget(self.keep, 3, 0, 1, 4)
        f.addWidget(self.btn_start, 4, 0, 1, 2)
        f.addWidget(self.btn_stop, 4, 2, 1, 2)
        f.addWidget(self.btn_estop, 5, 0, 1, 4)
        v.addWidget(g)
        # ---- prompt
        self.prompt_box = QtWidgets.QFrame()
        self.prompt_box.setObjectName("promptBox")        # theme colours (stylesheet)
        pl = QtWidgets.QHBoxLayout(self.prompt_box)
        self.prompt_lbl = QtWidgets.QLabel()
        self.prompt_lbl.setWordWrap(True)
        self.btn_prompt = QtWidgets.QPushButton("Done - continue")
        self.btn_prompt.setObjectName("important")
        self.btn_prompt.clicked.connect(self.answer_prompt)
        pl.addWidget(self.prompt_lbl, 1)
        pl.addWidget(self.btn_prompt)
        self.prompt_box.hide()
        v.addWidget(self.prompt_box)
        # ---- live
        g = QtWidgets.QGroupBox("Live data from the robot")
        gl = QtWidgets.QVBoxLayout(g)
        self.mirror = QtWidgets.QCheckBox("Show the robot in the 3D view and the main telemetry plots")
        self.mirror.setChecked(True)
        gl.addWidget(self.mirror)
        self.live_lbl = QtWidgets.QLabel("-")
        gl.addWidget(self.live_lbl)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setMinimumHeight(260)
        self.p_tilt = self.glw.addPlot(row=0, col=0, title="Tilt [deg]")
        self.p_tilt.addLegend(offset=(5, 5))
        self.c_roll = self.p_tilt.plot([], [], pen=pg.mkPen(PLOT_PENS[0], width=1.5), name="roll")
        self.c_pitch = self.p_tilt.plot([], [], pen=pg.mkPen(PLOT_PENS[1], width=1.5), name="pitch")
        self.p_w = self.glw.addPlot(row=1, col=0, title="Wheel speed [rad/s]: command (dashed) vs encoder")
        self.c_cmd, self.c_enc = [], []
        for i in range(3):
            self.c_cmd.append(self.p_w.plot([], [], pen=pg.mkPen(PLOT_PENS[i + 2], width=1.2, style=Qt.DashLine)))
            self.c_enc.append(self.p_w.plot([], [], pen=pg.mkPen(PLOT_PENS[i + 2], width=1.6)))
        self.p_w.setXLink(self.p_tilt)
        gl.addWidget(self.glw)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(3000)
        self.log.setMinimumHeight(120)
        gl.addWidget(self.log)
        v.addWidget(g, 1)

    def _update_buttons(self):
        on = self.link is not None and not self.link.closed
        self.btn_connect.setText("Disconnect" if on else "Connect")
        for b in (self.btn_policy, self.btn_geom, self.btn_log):
            b.setEnabled(on and not self.running)
        self.btn_start.setEnabled(on and not self.running)
        self.btn_stop.setEnabled(on and self.running)
        self.btn_estop.setEnabled(on)
        self.btn_sim.setText("Stop simulated robot" if self.sim_robot else "Simulated robot on this PC")

    def _say(self, text: str):
        self.log.appendPlainText(text)

    # ------------------------------------------------------------------ connection
    def toggle_connect(self):
        if self.link is not None:
            self.disconnect()
            return
        host = self.host.text().strip()
        if not host:
            QtWidgets.QMessageBox.information(self, "Robot", "Enter the robot's IP address (shown by jetson_agent.py).")
            return
        self.connect_to(host, self.port.value(), self.token.text().strip())

    def connect_to(self, host: str, port: int, token: str) -> bool:
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.link = RL.RobotLink.connect(host, port, token)
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.mw.error(e, f"connecting to the robot at {host}:{port}")
            return False
        QtWidgets.QApplication.restoreOverrideCursor()
        if not self.sim_robot:
            self.settings.setValue("jetson/host", host)
            self.settings.setValue("jetson/port", port)
            self.settings.setValue("jetson/token", token)
        self._show_status(self.link.hello)
        self.running = bool(self.link.hello.get("running"))
        self._say(f"Connected to {self.link.hello.get('host')} ({host}:{port})")
        self.mw.log(f"Robot connected: {self.link.hello.get('host')} at {host}:{port}")
        self.timer.start()
        self._update_buttons()
        self.connectionChanged.emit(True)
        return True

    def disconnect(self, reason: str = ""):
        self.timer.stop()
        if self.link is not None:
            self.link.close()
        self.link = None
        self.running = False
        self.prompt_box.hide()
        self.status.setText("Disconnected" + (f": {reason}" if reason else ""))
        if self.sim_robot:
            RL.stop_simulated_robot(self.sim_robot)
            self.sim_robot = None
        self._update_buttons()
        self.connectionChanged.emit(False)

    def start_sim_robot(self):
        if self.sim_robot:
            self.disconnect()
            return
        if self.link is not None:
            self.disconnect()
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pol = os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "best_policy.onnx")
            self.sim_robot = RL.start_simulated_robot(self.mw.cfg, pol if os.path.isfile(pol) else None)
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.mw.error(e, "starting the simulated robot")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        sr = self.sim_robot
        self._say(f"Simulated robot started on 127.0.0.1:{sr['port']} (package {sr['dir']})")
        if not self.connect_to(sr["host"], sr["port"], sr["token"]):
            RL.stop_simulated_robot(sr)
            self.sim_robot = None
        self._update_buttons()

    def _show_status(self, st: dict):
        cfg = st.get("config") or {}
        temp = st.get("cpu_temp_c")
        parts = [f"<b>{st.get('host', '?')}</b>" + (" (simulated robot)" if st.get("sim_only") else ""),
                 f"agent v{st.get('agent', '?')}, Python {st.get('python', '?')}",
                 f"CPU {temp:.0f} °C" if temp is not None else "",
                 f"disk free {st['disk_free_mb'] / 1000:.1f} GB" if st.get("disk_free_mb") else "",
                 "<b>RUNNING</b>" if st.get("running") else "idle"]
        if cfg:
            parts.append(f"config: ball R={cfg.get('ball_radius_m')} m, zenith {cfg.get('zenith_angle_deg')}°, "
                         f"policy {cfg.get('policy_onnx') or '-'}")
            rc = self.mw.cfg.robot
            if cfg.get("ball_radius_m") and (abs(cfg["ball_radius_m"] - rc.ball_radius_m) > 1e-6 or
                                             abs(cfg.get("zenith_angle_deg", 0) - rc.zenith_angle_deg) > 1e-6):
                parts.append("<span style='color:#ffb300'>⚠ robot geometry differs from the simulator - press "
                             "'Send geometry settings'</span>")
        self.status.setText(" · ".join(p for p in parts if p))

    # ------------------------------------------------------------------ files
    def _guard(self, fn, what):
        try:
            return fn()
        except Exception as e:
            self.mw.error(e, what)
            return None

    def send_policy(self):
        ws = os.path.abspath(self.mw.cfg.workspace_dir)
        src = os.path.join(ws, "best_policy.onnx")
        if not os.path.isfile(src):
            src = self.mw._best_or_initial()
            if not src:
                return
        r = self._guard(lambda: self.link.upload_file("policy/best_policy.onnx", src), "uploading the policy")
        if r is None:
            return
        js = os.path.splitext(src)[0] + ".json"
        if os.path.isfile(js):
            self._guard(lambda: self.link.upload_file("policy/best_policy.json", js), "uploading the policy")
        self._say(f"Policy sent: {os.path.basename(src)} -> policy/best_policy.onnx ({r['size'] / 1024:.0f} kB)")
        self.mw.log(f"Robot: policy uploaded ({src})")

    def send_geometry(self):
        r = self._guard(lambda: self.link.update_config(RL.hw_geometry_values(self.mw.cfg)), "updating the robot config")
        if r is None:
            return
        ch = r.get("changed", {})
        self._say("Geometry sent: " + (", ".join(f"{k} {a} -> {b}" for k, (a, b) in ch.items()) if ch
                                         else "already up to date"))
        self._request_status()

    def fetch_log(self):
        data = self._guard(lambda: self.link.get_file("jetson_run_log.csv"), "downloading the run log")
        if data is None:
            return
        d = os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "robot_logs")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"jetson_run_log_{timestamp()}.csv")
        with open(p, "wb") as f:
            f.write(data)
        self._say(f"Run log saved: {p}  (Tools → Compare robot log with simulator)")
        self.mw.log(f"Robot run log -> {p}")
        self.last_log = p

    # ------------------------------------------------------------------ runs
    def run_args(self, test: str = "", controller: str = "classical", seconds: float = 0.0, **extra) -> dict:
        a = {"test": test, "controller": controller or "classical", "dry_run": self.dry.isChecked(),
             "keep_running": self.keep.isChecked()}
        if seconds:
            a["seconds"] = float(seconds)
        a.update({k: v for k, v in extra.items() if v is not None})
        return a

    def start_run(self, args: Optional[dict] = None) -> bool:
        if self.link is None:
            return False
        if not isinstance(args, dict):
            test, ctrl = self.mode.currentData()
            args = self.run_args(test, ctrl, self.seconds.value())
        if not args.get("test") and not args.get("dry_run") and not args.get("_confirmed"):
            if QtWidgets.QMessageBox.question(
                    self, "Start balancing?", "The motors will move.\n\nTether attached, kill switch in reach, people "
                                              "clear of the robot?") != QtWidgets.QMessageBox.Yes:
                return False
        args = {k: v for k, v in args.items() if not k.startswith("_")}
        r = self._guard(lambda: self.link.start(**args), "starting the run")
        if r is None:
            return False
        self.running = True
        self.hist.clear()
        self.run_stats = {"t0": time.time(), "max_tilt_deg": 0.0, "drift_m": 0.0, "args": args}
        if self.mirror.isChecked():
            self.mw.begin_robot_mirror()
        self._say(f"▶ started {args.get('test') or 'balance (' + args.get('controller', '') + ')'}")
        self._update_buttons()
        return True

    def stop_run(self):
        if self.link is not None:
            self._guard(self.link.stop, "stopping the run")

    def estop(self):
        """Stop the run and zero every driver. Safe to call any time (also from the global Esc)."""
        if self.link is None or self.link.closed:
            return
        try:
            self.link.estop()
            self._say("⛔ E-STOP sent - runner stopped, motors commanded to zero")
        except Exception as e:
            self.mw.error(e, "sending the E-STOP (switch the motor power off!)")
        self.mw.log("⛔ Robot E-STOP")

    def answer_prompt(self):
        if self.link is not None:
            self._guard(lambda: self.link.answer(""), "answering the robot")
        self.prompt_box.hide()

    def _request_status(self):
        if self.link is not None and not self.link.closed:
            try:
                self.link.send("status")
                self._last_status_req = time.time()
            except Exception:
                pass

    # ------------------------------------------------------------------ events
    def _poll(self):
        if self.link is None:
            return
        evs = self.link.drain()
        tels = []
        for ev in evs:
            t = ev.get("type")
            if t == "tel":
                tels.append(ev)
            elif t == "log":
                self._say(ev.get("line", ""))
            elif t == "prompt":
                self.prompt_lbl.setText("<b>Robot asks:</b> " + ev.get("text", ""))
                self.prompt_box.show()
            elif t == "exit":
                if tels:                       # telemetry that arrived before the exit belongs to this run
                    self._telemetry(tels)
                    tels = []
                self._finished(ev)
            elif t == "status":
                self._show_status(ev)
            elif t == "estopped":
                self.running = False
                self.prompt_box.hide()
                self._update_buttons()
            elif t == "error":
                self._say("Robot error: " + ev.get("error", ""))
            elif t == "disconnected":
                reason = self.link.close_reason if self.link else ""
                self.mw.log("Robot connection lost")
                self.disconnect(reason or "connection lost")
                self.mw.error(ConnectionResetError("connection reset by the robot"), "talking to the robot")
                return
        if tels:
            self._telemetry(tels)
        if time.time() - self._last_status_req > 3.0:
            self._request_status()

    def _telemetry(self, tels: List[dict]):
        for d in tels:
            rpy = d.get("rpy_deg", [0, 0, 0])
            tilt = d.get("tilt_deg", math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(rpy[0])) *
                                                                          math.cos(math.radians(rpy[1])))))))
            self.hist.append((d.get("t", 0.0), rpy[0], rpy[1], *d.get("cmd", [0, 0, 0]), *d.get("enc_v", [0, 0, 0])))
            if self.run_stats:
                self.run_stats["max_tilt_deg"] = max(self.run_stats.get("max_tilt_deg", 0.0), tilt)
                if "odo" in d:
                    self.run_stats["drift_m"] = float(math.hypot(*d["odo"]))
                self.run_stats["t_last"] = d.get("t", 0.0)
        last = tels[-1]
        rpy = last.get("rpy_deg", [0, 0, 0])
        extra = f"   loop {last['loop_ms']:.1f} ms" if "loop_ms" in last else ""
        extra += f"   odometry ({last['odo'][0]:+.2f}, {last['odo'][1]:+.2f}) m" if "odo" in last else ""
        self.live_lbl.setText(f"t = {last.get('t', 0):.1f} s   roll {rpy[0]:+.2f}°   pitch {rpy[1]:+.2f}°{extra}")
        a = np.array(self.hist, dtype=float)
        if len(a):
            self.c_roll.setData(a[:, 0], a[:, 1])
            self.c_pitch.setData(a[:, 0], a[:, 2])
            for i in range(3):
                self.c_cmd[i].setData(a[:, 0], a[:, 3 + i])
                self.c_enc[i].setData(a[:, 0], a[:, 6 + i])
        if self.mirror.isChecked() and self.running:
            self.mw.mirror_robot(tels)

    def _finished(self, ev: dict):
        self.running = False
        self.prompt_box.hide()
        st = dict(self.run_stats)
        st.update(code=ev.get("code"), run=ev.get("run") or {}, duration_s=float(st.get("t_last", 0.0)))
        saved = []
        d = os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "robot_results")
        for r in ev.get("results", []):
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, os.path.basename(r["name"]))
            data = base64.b64decode(r["data"])
            with open(p, "wb") as f:
                f.write(data)
            saved.append(p)
            if p.endswith(".json"):
                try:
                    js = json.loads(data.decode())
                    self.resultReceived.emit(js.get("test", ""), js, p)
                except ValueError:
                    pass
        st["results"] = saved
        code = ev.get("code")
        self._say(f"■ finished (exit code {code})" + (f" - results: {', '.join(map(os.path.basename, saved))}"
                                                      if saved else ""))
        self.mw.log(f"Robot run finished (code {code}), max tilt {st.get('max_tilt_deg', 0):.1f}°, "
                    f"{len(saved)} result file(s) in {d}")
        self.mw.end_robot_mirror()
        self._update_buttons()
        self.runFinished.emit(st)

    def shutdown(self):
        if self.running:
            try:
                self.link.stop()
            except Exception:
                pass
        self.disconnect()
