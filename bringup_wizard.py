"""Hardware bring-up wizard: from the first motor on the bench to the first balance, one step at a time.

Every step explains what to do (with the wiring diagram where it helps), runs the test for you when the robot or
the bench Arduino is connected, compares the measurement with the simulator's prediction, saves PASS / CHECK and
can write the measured values back into the simulator. Progress is stored in <workspace>/bringup_progress.json,
so the wizard can be closed and continued later.

The measurement steps are the entries of verification_examples.CATALOG; the wizard only adds the order, the
wiring / connection steps and the automation (tab 'Robot (Jetson)' and the Stepper Bench).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

import verification_examples as V
from hardware_widgets import WiringDiagram

STEPS: List[dict] = [
    {"key": "start", "kind": "info", "title": "Before you start"},
    {"key": "bench_wiring", "kind": "wiring", "title": "Wire one motor on the bench", "diagram": "bench"},
    {"key": "stepper_bench", "kind": "bench"},
    {"key": "measure_robot", "kind": "catalog"},
    {"key": "ball_coastdown", "kind": "catalog", "optional": True},
    {"key": "robot_wiring", "kind": "wiring", "title": "Wire the robot head", "diagram": "robot"},
    {"key": "connect", "kind": "connect", "title": "Connect to the robot"},
    {"key": "encoder_turns", "kind": "catalog"},
    {"key": "signs", "kind": "catalog"},
    {"key": "imu_noise", "kind": "catalog"},
    {"key": "motor_step", "kind": "catalog"},
    {"key": "transmission_ratio", "kind": "catalog", "optional": True},
    {"key": "spin_in_place", "kind": "catalog"},
    {"key": "straight_line", "kind": "catalog"},
    {"key": "fall_time", "kind": "catalog"},
    {"key": "first_balance", "kind": "balance", "controller": "classical", "seconds": 30},
    {"key": "push_recovery", "kind": "catalog", "optional": True},
    {"key": "rl_balance", "kind": "balance", "controller": "policy", "seconds": 30,
     "title": "First balance with the trained RL policy"},
]

INFO = {
    "start": """<h2>Hardware bring-up</h2>
<p>This wizard takes you from a single motor on the table to the robot balancing on its own - in small steps,
so a problem shows up where it is easy to find. Each step compares your measurement with what the simulator
predicts. A <b style='color:#3ccf7e'>PASS</b> means the simulator matches your hardware for that part;
a <b style='color:#e5484d'>CHECK</b> tells you what to look at.</p>
<p><b>You need:</b> one motor + TMC2208 + AS5600 + an Arduino for the bench steps; then the assembled robot,
the Jetson with the exported package (<i>File → Export → Jetson deployment package</i>) and
<code>python3 jetson_agent.py</code> running on it.</p>
<p><b>Safety rules for every step</b></p><ul>
<li>Robot on a stand (ball removed) until the step says otherwise.</li>
<li>Kill switch on the motor supply within reach; a tether rope for every balancing step.</li>
<li><b>Esc</b> anywhere in the app (or the red E-STOP in the Robot tab) stops the robot immediately.</li></ul>
<p>Steps marked <i>optional</i> improve the simulator but can be skipped. Your progress is saved automatically.</p>""",
    "bench_wiring": """<h2>Wire one motor on the bench</h2>
<p>Wire one stepper exactly as below, with the omniwheel on the shaft and the motor clamped so the wheel spins freely.
Then upload the bench sketch: tab <b>Stepper Bench</b> → <b>Upload sketch…</b> (or <i>Tools → Upload Arduino bench
sketch</i>).</p>""",
    "robot_wiring": """<h2>Wire the robot head</h2>
<p>Wire the Jetson, the IMU board, the encoder multiplexer and the three drivers as shown. Robot on a stand,
ball removed, motor supply <b>off</b> while wiring.</p>""",
    "connect": """<h2>Connect to the robot</h2><ol>
<li>Export the package: <i>File → Export → Jetson deployment package</i>, copy it to the Jetson and unzip it.</li>
<li>On the Jetson: <code>cd bb8_jetson && python3 jetson_agent.py</code> - it prints the robot's address and the
access key (the key is already filled in on this PC if you exported the package here).</li>
<li>Open the tab <b>Robot (Jetson)</b> (button below), enter the address, press <b>Connect</b>.</li>
<li>Press <b>Send geometry settings</b> there so the robot uses the same dimensions as the simulator.</li></ol>
<p>No robot yet? <b>Simulated robot on this PC</b> in the same tab lets you click through all steps.</p>""",
}

ICON = {"pass": "✔", "fail": "✘", "skipped": "⤼", "done": "✔", None: "○"}
COLOR = {"pass": "#3ccf7e", "done": "#3ccf7e", "fail": "#e5484d", "skipped": "#9aa3ad", None: "#c9d1d9"}


def step_title(st: dict) -> str:
    if st.get("title"):
        return st["title"]
    ex = V.BY_KEY.get(st["key"])
    return ex.title.split(". ", 1)[-1] if ex else st["key"]


class BringupWizard(QtWidgets.QDialog):
    def __init__(self, mw):
        super().__init__(mw)
        self.mw = mw
        self.setWindowTitle("Hardware bring-up wizard (real robot)")
        self.resize(1240, 820)
        self.setModal(False)
        self.progress: Dict[str, dict] = self._load()
        self.pred_cache: Dict[str, dict] = {}
        self.waiting: Optional[str] = None
        self.inputs: Dict[str, QtWidgets.QWidget] = {}
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, len([s for s in STEPS if not s.get("optional")]))
        left.addWidget(self.bar)
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(400)
        self.list.setMinimumWidth(330)
        self.list.setWordWrap(True)
        left.addWidget(self.list, 1)
        lay.addLayout(left)
        right = QtWidgets.QVBoxLayout()
        self.text = QtWidgets.QTextBrowser()
        self.text.setOpenExternalLinks(True)
        right.addWidget(self.text, 3)
        self.diagram = WiringDiagram("bench")
        self.diagram.setMinimumHeight(380)
        right.addWidget(self.diagram, 4)
        # actions
        self.actions = QtWidgets.QHBoxLayout()
        right.addLayout(self.actions)
        self.form_box = QtWidgets.QGroupBox("Your measurement (filled in automatically when the test runs here)")
        self.form = QtWidgets.QFormLayout(self.form_box)
        right.addWidget(self.form_box)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Quantity", "Simulator", "Measured", "Error", "Verdict"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(170)
        right.addWidget(self.table)
        self.verdict = QtWidgets.QLabel()
        self.verdict.setWordWrap(True)
        right.addWidget(self.verdict)
        nav = QtWidgets.QHBoxLayout()
        self.btn_back = QtWidgets.QPushButton("◀ Back")
        self.btn_skip = QtWidgets.QPushButton("Skip this step")
        self.btn_done = QtWidgets.QPushButton("Mark as done")
        self.btn_done.setObjectName("important")
        self.btn_next = QtWidgets.QPushButton("Next ▶")
        self.btn_next.setObjectName("accent")
        self.btn_reset = QtWidgets.QPushButton("Start over…")
        nav.addWidget(self.btn_reset)
        nav.addStretch(1)
        for b in (self.btn_back, self.btn_skip, self.btn_done, self.btn_next):
            nav.addWidget(b)
        right.addLayout(nav)
        lay.addLayout(right, 1)
        self.btn_back.clicked.connect(lambda: self.goto(self.list.currentRow() - 1))
        self.btn_next.clicked.connect(lambda: self.goto(self.list.currentRow() + 1))
        self.btn_skip.clicked.connect(lambda: self._set_status("skipped", advance=True))
        self.btn_done.clicked.connect(lambda: self._set_status("done", advance=True))
        self.btn_reset.clicked.connect(self.start_over)
        self.list.currentRowChanged.connect(self.show_step)
        rp = self.mw.robot_panel
        rp.resultReceived.connect(self._on_result)
        rp.runFinished.connect(self._on_run_finished)
        rp.connectionChanged.connect(lambda _on: self.show_step(self.list.currentRow()))
        self._refresh_list()
        self.goto(self.first_open())

    # ------------------------------------------------------------------ persistence
    def _path(self) -> str:
        return os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "bringup_progress.json")

    def _load(self) -> Dict[str, dict]:
        try:
            with open(self._path()) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save(self):
        os.makedirs(os.path.dirname(self._path()), exist_ok=True)
        with open(self._path(), "w") as f:
            json.dump(self.progress, f, indent=2)

    def status(self, key: str) -> Optional[str]:
        return (self.progress.get(key) or {}).get("status")

    def first_open(self) -> int:
        for i, st in enumerate(STEPS):
            if self.status(st["key"]) not in ("pass", "done", "skipped"):
                return i
        return len(STEPS) - 1

    def start_over(self):
        if QtWidgets.QMessageBox.question(self, "Start over", "Forget all results of the wizard?") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.progress = {}
        self._save()
        self._refresh_list()
        self.goto(0)

    def _refresh_list(self):
        row = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for i, st in enumerate(STEPS):
            s = self.status(st["key"])
            it = QtWidgets.QListWidgetItem(f"{ICON[s]}  {i + 1}. {step_title(st)}"
                                           + ("  (optional)" if st.get("optional") else ""))
            it.setForeground(QtGui.QColor(COLOR[s]))
            self.list.addItem(it)
        self.list.setCurrentRow(max(0, row))
        self.list.blockSignals(False)
        done = sum(1 for st in STEPS if not st.get("optional") and self.status(st["key"]) in ("pass", "done", "skipped"))
        self.bar.setValue(done)
        self.bar.setFormat(f"{done} of {self.bar.maximum()} steps done")

    def _set_status(self, status: str, measured: Optional[dict] = None, advance: bool = False, note: str = ""):
        key = STEPS[self.list.currentRow()]["key"]
        entry = self.progress.get(key, {})
        entry.update(status=status, time=time.strftime("%Y-%m-%d %H:%M"))
        if measured is not None:
            entry["measured"] = measured
        if note:
            entry["note"] = note
        self.progress[key] = entry
        self._save()
        self._refresh_list()
        self.mw.log(f"Bring-up: {step_title(STEPS[self.list.currentRow()])} -> {status.upper()}")
        if advance:
            self.goto(self.list.currentRow() + 1)

    def goto(self, i: int):
        i = max(0, min(len(STEPS) - 1, i))
        if self.list.currentRow() == i:
            self.show_step(i)
        else:
            self.list.setCurrentRow(i)

    # ------------------------------------------------------------------ step pages
    def _clear_actions(self):
        while self.actions.count():
            w = self.actions.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _action(self, text: str, fn, accent: bool = False, enabled: bool = True, tip: str = ""):
        b = QtWidgets.QPushButton(text)
        if accent:
            b.setObjectName("accent")
        b.setEnabled(enabled)
        if tip:
            b.setToolTip(tip)
        b.clicked.connect(fn)
        self.actions.addWidget(b)
        return b

    def show_step(self, i: int):
        if i < 0:
            return
        st = STEPS[i]
        kind = st["kind"]
        self._clear_actions()
        self.table.setRowCount(0)
        self.verdict.setText("")
        self.btn_back.setEnabled(i > 0)
        self.btn_next.setEnabled(i < len(STEPS) - 1)
        self.btn_done.setVisible(kind in ("info", "wiring", "connect"))
        self.diagram.setVisible(kind == "wiring")
        self.text.setMaximumHeight(150 if kind == "wiring" else 16777215)
        ex = V.BY_KEY.get(st["key"])
        self.form_box.setVisible(ex is not None)
        self.table.setVisible(ex is not None or kind == "balance")
        prev = self.progress.get(st["key"], {})
        if kind in ("info", "wiring", "connect"):
            self.text.setHtml(INFO[st["key"]])
            if kind == "wiring":
                self.diagram.set_key(st["diagram"])
                if st["diagram"] == "bench":
                    self._action("Upload the bench sketch…", self._upload_sketch)
            if kind == "connect":
                rp = self.mw.robot_panel
                on = rp.link is not None
                self._action("Open the Robot (Jetson) tab", self._open_robot_tab, accent=not on)
                if on:
                    self.verdict.setText(f"<span style='color:#3ccf7e'>Connected to "
                                         f"{rp.link.hello.get('host', 'the robot')}.</span> Press 'Mark as done'.")
                else:
                    self.verdict.setText("Not connected yet.")
            self._build_form(None)
        else:
            self._show_measure_step(st, ex)
        if prev.get("measured"):
            self._fill(prev["measured"])
            if ex is not None and st["key"] in self.pred_cache:
                self._compare(st, ex, save=False)
        s = prev.get("status")
        if s:
            self.verdict.setText((self.verdict.text() + "<br>" if self.verdict.text() else "") +
                                 f"<span style='color:{COLOR[s]}'>Saved result: <b>{s.upper()}</b> "
                                 f"({prev.get('time', '')})</span>" + (f" - {prev['note']}" if prev.get("note") else ""))

    def _show_measure_step(self, st: dict, ex):
        rp = self.mw.robot_panel
        connected = rp.link is not None
        if st["kind"] == "balance":
            ctrl = st["controller"]
            what = "the classical controller" if ctrl == "classical" else "the trained RL policy"
            self.text.setHtml(
                f"<h2>{step_title(st)}</h2><p>The robot balances with {what} for {st['seconds']} s. The wizard "
                f"records the maximum tilt and how far it drifted, and compares them with the simulator.</p><ol>"
                f"<li>Ball on the floor, head placed on top, tether attached, kill switch in reach.</li>"
                + ("<li>First press <b>Send trained policy</b> in the Robot tab.</li>" if ctrl == "policy" else "")
                + "<li>Hold the head upright, press <b>Start</b> below and let go gently.</li>"
                  "<li>Esc / E-STOP stops it immediately.</li></ol>"
                  "<p style='color:#e5484d'><b>Safety:</b> tether + kill switch. Stay clear of head height.</p>")
            self._build_form(V.BY_KEY["first_balance"])
            self._action(f"▶ Start balancing ({st['seconds']} s)", lambda: self._run_balance(st), accent=True,
                         enabled=connected, tip="" if connected else "Connect to the robot first")
            if not connected:
                self._action("Connect to the robot…", self._open_robot_tab)
            self._action("Check my numbers", lambda: self._compare(st, V.BY_KEY["first_balance"]))
            return
        steps = "".join(f"<li>{s}</li>" for s in ex.steps)
        safety = f"<p style='color:#e5484d'><b>Safety:</b> {ex.safety}</p>" if ex.safety else ""
        auto = ""
        if st["kind"] == "bench":
            auto = ("<p><b>Automatic:</b> run the profiles in the <b>Stepper Bench</b> tab, then press "
                    "<b>Use the bench result</b> below.</p>")
        elif ex.runner_test:
            auto = ("<p><b>Automatic:</b> press <b>Run on the robot</b> - the robot asks for each action in a yellow "
                    "box in the Robot tab and the result comes back here.</p>")
        self.text.setHtml(f"<h2>{step_title(st)}</h2><p><i>~{ex.minutes} min</i> - {ex.why}</p>"
                          f"<p><b>You need:</b> {', '.join(ex.equipment)}</p><ol>{steps}</ol>{auto}{safety}")
        self._build_form(ex)
        if st["kind"] == "bench":
            self._action("Open the Stepper Bench", self._open_bench, accent=True)
            self._action("Use the bench result", self._use_bench_result)
        elif ex.runner_test:
            self._action("▶ Run on the robot", lambda: self._run_test(st, ex), accent=True, enabled=connected,
                         tip="" if connected else "Connect to the robot first (step 'Connect to the robot')")
            if not connected:
                self._action("Connect to the robot…", self._open_robot_tab)
        self._action("Check my numbers", lambda: self._compare(st, ex))
        if ex.apply is not None:
            self._action(ex.apply_label or "Apply to the simulator", lambda: self._apply(ex))

    def _build_form(self, ex):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.inputs = {}
        if ex is None:
            return
        for f in ex.fields:
            if f.key.endswith(("_positive", "_ccw", "_down")):
                w = QtWidgets.QCheckBox("yes")
            else:
                w = QtWidgets.QDoubleSpinBox()
                w.setRange(-1e6, 1e6)
                w.setDecimals(4)
                w.setSpecialValueText("—")
                w.setValue(-1e6)
                w.setSuffix(f" {f.unit}" if f.unit else "")
            self.form.addRow(f.label, w)
            self.inputs[f.key] = w

    def _fill(self, measured: Dict[str, float]):
        for k, v in measured.items():
            w = self.inputs.get(k)
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(v))
            elif w is not None and v is not None:
                w.setValue(float(v))

    def _measured(self) -> Dict[str, float]:
        out = {}
        for k, w in self.inputs.items():
            if isinstance(w, QtWidgets.QCheckBox):
                out[k] = w.isChecked()
            elif w.value() > -1e5:
                out[k] = w.value()
        return out

    # ------------------------------------------------------------------ actions
    def _open_robot_tab(self):
        self.mw.right_tabs.setCurrentWidget(self.mw._robot_tab)
        self.mw.raise_()

    def _open_bench(self):
        idx = self.mw.model_combo.findText("Stepper Bench (motor + encoder)")
        if idx >= 0 and self.mw.model_combo.currentIndex() != idx:
            self.mw.model_combo.setCurrentIndex(idx)
            self.mw._model_changed(idx)
        self.mw.cfg_tabs.setCurrentWidget(self.mw._bench_tab)
        self.mw.raise_()

    def _upload_sketch(self):
        from hardware_widgets import UploadDialog
        UploadDialog(self, self.mw.cfg.bench.serial_port, on_error=self.mw.error).exec()

    def _prediction(self, ex) -> dict:
        if ex.key not in self.pred_cache:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.pred_cache[ex.key] = ex.predict(self.mw.cfg)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        return self.pred_cache[ex.key]

    def _compare(self, st: dict, ex, save: bool = True) -> Optional[bool]:
        meas = self._measured()
        if not meas:
            self.verdict.setText("Enter your measurement first (or run the test).")
            return None
        if st["kind"] == "balance" and st["controller"] == "policy":
            pred = {"balanced_s": float(st["seconds"]), "max_tilt_deg": 5.0, "drift_after_30s_m": 0.3}
        else:
            pred = self._prediction(ex)
        rows = V.compare(ex, meas, pred)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            fmt = lambda v: "—" if v is None else (str(v) if isinstance(v, bool) else f"{v:.4g}")
            err = r.get("error")
            err_s = "—" if err is None else (f"{err * 100:+.1f} %" if r.get("rel") else f"{err:+.3g}")
            verdict = "—" if r["ok"] is None else ("PASS" if r["ok"] else "CHECK")
            for j, v in enumerate((r["field"], fmt(r["predicted"]), fmt(r["measured"]), err_s, verdict)):
                it = QtWidgets.QTableWidgetItem(v)
                if j == 4 and r["ok"] is not None:
                    it.setForeground(QtGui.QColor("#3ccf7e" if r["ok"] else "#e5484d"))
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        oks = [r["ok"] for r in rows if r["ok"] is not None]
        if st["kind"] == "balance":       # balancing: what matters is that it did not fall and stayed near
            oks = [meas.get("balanced_s", 0) >= st["seconds"] - 0.5, meas.get("max_tilt_deg", 99) < 10.0]
        ok = bool(oks) and all(oks)
        if ok:
            self.verdict.setText("<b style='color:#3ccf7e'>PASS</b> - the simulator matches your hardware here.")
        else:
            bad = ", ".join(r["field"] for r in rows if r["ok"] is False) or "see the table"
            hint = ex.steps[-1] if ex.steps else ""
            if st["kind"] == "balance":
                hint = ("It fell or tilted more than 10°. Re-check the steps marked CHECK above (signs, motor step, "
                        "fall time), the motor current and the head CoG height, then try again.")
            self.verdict.setText(f"<b style='color:#e5484d'>CHECK</b> - differs: {bad}. {hint}")
        if save:
            self._set_status("pass" if ok else "fail", meas)
        return ok

    def _apply(self, ex):
        meas = self._measured()
        if not meas:
            self.verdict.setText("Enter (or run) your measurement first.")
            return
        changes = ex.apply(self.mw.cfg, meas)
        if changes:
            self.mw.config_applied_externally("\n".join(changes))
            self.pred_cache.clear()
            self.verdict.setText("Simulator updated:<br>" + "<br>".join(changes))

    def _run_test(self, st: dict, ex):
        rp = self.mw.robot_panel
        args = rp.run_args(test=ex.runner_test)
        if rp.start_run(args):
            self.waiting = st["key"]
            self.verdict.setText("Running on the robot… follow the instructions in the yellow box of the Robot tab.")
            self._open_robot_tab()

    def _run_balance(self, st: dict):
        rp = self.mw.robot_panel
        if rp.start_run(rp.run_args(controller=st["controller"], seconds=st["seconds"])):
            self.waiting = st["key"]
            self.verdict.setText("Balancing… (Esc = stop)")

    def _use_bench_result(self):
        bp = self.mw.bench_panel
        if bp.real_trace is None:
            self.verdict.setText("No hardware run in the Stepper Bench yet - connect the Arduino and press "
                                 "'Run profile on hardware' there first.")
            return
        import stepper_bench as SB
        a = SB.analyze(bp.real_trace, self.mw.cfg)
        meas = {"speed_ratio": a["speed_ratio"]}
        if bp.identified.get("latency_s") is not None:
            meas["latency_s"] = bp.identified["latency_s"]
        if self.mw.cfg.bench.profile == "move":
            meas["turns_measured"] = a["turns_measured"]
        self._fill(meas)
        self._compare(STEPS[self.list.currentRow()], V.BY_KEY["stepper_bench"])

    # ------------------------------------------------------------------ robot callbacks
    def _step_index(self, key: str) -> int:
        return next(i for i, s in enumerate(STEPS) if s["key"] == key)

    def _on_result(self, test: str, js: dict, path: str):
        key, meas = V.import_runner_json(path)
        if self.waiting is None and key not in V.BY_KEY:
            return
        target = self.waiting if self.waiting and V.BY_KEY.get(self.waiting) and \
            V.BY_KEY[self.waiting].runner_test == test else key
        if target not in [s["key"] for s in STEPS]:
            return
        self.waiting = None
        self.goto(self._step_index(target))
        self._fill(meas)
        self._compare(STEPS[self._step_index(target)], V.BY_KEY[target])
        self.show()
        self.raise_()

    def _on_run_finished(self, st: dict):
        key = self.waiting
        if key is None or STEPS[self._step_index(key)]["kind"] != "balance":
            return
        self.waiting = None
        step = STEPS[self._step_index(key)]
        self.goto(self._step_index(key))
        meas = {"balanced_s": round(float(st.get("duration_s", 0.0)), 2),
                "max_tilt_deg": round(float(st.get("max_tilt_deg", 0.0)), 2),
                "drift_after_30s_m": round(float(st.get("drift_m", 0.0)), 3)}
        self._fill(meas)
        self._compare(step, V.BY_KEY["first_balance"])
        self.show()
        self.raise_()
