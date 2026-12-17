"""
gui_widgets.py
==============

Widgets and helpers of the main window: the MuJoCo viewport, the agent grid, the timeline recorder,
telemetry / training plots, the distribution editor, spin-box helpers. Split out of main_gui.py.
"""
from __future__ import annotations

import collections
import csv
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import pyqtgraph as pg
import render_setup
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QTimer, Qt, Signal
from bb8_gym_env import quat_to_rpy, wrap_pi
from config_and_distributions import AppConfig, DIST_MODES, DistributionParameter, PLOT_PENS, RAMP_GROUPS, THEMES


def _alive(obj) -> bool:
    """False for Qt objects already deleted (e.g. buttons of a rebuilt settings tab)."""
    try:
        import shiboken6
        return shiboken6.isValid(obj)
    except Exception:
        return True


def move_camera(model, action, dx: float, dy: float, scene, cam) -> None:
    """mjv_moveCamera across MuJoCo versions: 3.x dropped the scene argument in newer releases."""
    try:
        mujoco.mjv_moveCamera(model, action, dx, dy, cam)
    except TypeError:
        mujoco.mjv_moveCamera(model, action, dx, dy, scene, cam)


def safe_event(fn):
    """An exception inside a Qt event handler can take the whole app down (PySide6): log it instead."""
    import functools

    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception as e:                       # noqa: BLE001 - never let the 3D view crash the app
            w = self.window()
            if hasattr(w, "log") and not getattr(self, "_event_error_logged", False):
                self._event_error_logged = True
                w.log(f"3D view: {type(e).__name__}: {e} (interaction ignored)")
            return None
    return wrapper


class MjViewport(QtWidgets.QWidget):
    bodySelected = Signal(int, int)        # body id, geom id
    targetPicked = Signal(float, float)
    softwareRenderingRequested = Signal()

    def __init__(self, parent=None, interactive: bool = True, label: str = "", max_size=(1920, 1200)):
        super().__init__(parent)
        self.setMinimumSize(160, 120)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.renderer: Optional[mujoco.Renderer] = None
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.interactive = interactive
        self.label = label
        self.overlay = ""
        self.highlight_geoms: set = set()
        self.follow_body = -1
        self.max_size = max_size
        self.image: Optional[QtGui.QImage] = None
        self.error: Optional[str] = None
        self.enabled = True
        self.hfield_upload: Optional[int] = None
        self.overlay_fn: Optional[Callable] = None      # extra scene geoms (gui_addons.Overlays)
        self._press = None
        self._btn = None
        self.fail_panel: Optional[QtWidgets.QFrame] = None
        self.error_detail = ""

    # ---- renderer failure help -------------------------------------------
    def _show_failure(self, err: Exception) -> None:
        self.error_detail = f"{type(err).__name__}: {err}"
        self.error = "3D view unavailable"
        if not self.interactive:                       # small grid tiles: text only
            self.error = f"3D view unavailable ({err})"
            return
        if self.fail_panel is None:
            self.fail_panel = self._build_fail_panel()
        self._fail_msg.setText(self._failure_text())
        self.fail_panel.show()
        self._place_fail_panel()

    def _failure_text(self) -> str:
        sw = render_setup.STATE["mode"].startswith("software")
        hints = "".join(f"<li>{h}</li>" for h in render_setup.environment_hints())
        return (f"<h3 style='margin:0'>The 3D view could not start</h3>"
                f"<p>This computer did not give the app a working OpenGL graphics context. Everything else "
                f"(simulation, training, plots, hardware) keeps working.</p><b>Likely cause</b><ul>{hints}</ul>"
                + ("" if sw else "<p><b>Software rendering</b> draws the 3D view on the CPU instead. It is slower "
                                 "but works almost everywhere.</p>")
                + f"<p style='color:#8a93a0;font-size:8pt'>Technical: {self.error_detail}<br>"
                  f"Rendering mode: {render_setup.STATE['mode']} ({render_setup.STATE['detail']})</p>")

    def _build_fail_panel(self) -> QtWidgets.QFrame:
        fr = QtWidgets.QFrame(self)
        fr.setObjectName("failPanel")
        fr.setStyleSheet("#failPanel{background:#161a20;border:1px solid #ff8a3d;border-radius:8px}"
                         "#failPanel QLabel{color:#e6e9ee}")
        lay = QtWidgets.QVBoxLayout(fr)
        self._fail_msg = QtWidgets.QLabel()
        self._fail_msg.setWordWrap(True)
        self._fail_msg.setTextFormat(Qt.RichText)
        lay.addWidget(self._fail_msg)
        row = QtWidgets.QHBoxLayout()
        self.btn_software = QtWidgets.QPushButton("Use software rendering (restart)")
        self.btn_software.setObjectName("important")
        self.btn_software.clicked.connect(self.softwareRenderingRequested.emit)
        self.btn_software.setVisible(not render_setup.STATE["mode"].startswith("software"))
        retry = QtWidgets.QPushButton("Try again")
        retry.clicked.connect(self.retry_render)
        copy = QtWidgets.QPushButton("Copy details")
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(
            QtGui.QTextDocument(self._fail_msg.text()).toPlainText()))
        hide = QtWidgets.QPushButton("Continue without 3D")
        hide.clicked.connect(fr.hide)
        for b in (self.btn_software, retry, copy, hide):
            row.addWidget(b)
        lay.addLayout(row)
        return fr

    def _place_fail_panel(self):
        if self.fail_panel is not None:
            w = min(self.width() - 24, 640)
            self.fail_panel.setFixedWidth(max(200, w))
            self.fail_panel.adjustSize()
            self.fail_panel.move((self.width() - self.fail_panel.width()) // 2,
                                 max(8, (self.height() - self.fail_panel.height()) // 2))

    def retry_render(self):
        self.error = None
        self.enabled = True
        if self.fail_panel is not None:
            self.fail_panel.hide()
        self.render_now()

    # ---- model / renderer ---------------------------------------------
    def set_model(self, model, data, keep_camera: bool = False, follow_body: int = -1) -> None:
        self.release()
        self.model, self.data = model, data
        self.follow_body = follow_body
        self.highlight_geoms = set()
        if not keep_camera and model is not None:
            mujoco.mjv_defaultFreeCamera(model, self.cam)
            self.cam.distance = 2.4
            self.cam.elevation = -14
            self.cam.azimuth = 150
            self.cam.lookat[:] = [0, 0, 0.36]
        self.error = None
        self.enabled = True

    def release(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = None

    def _ensure_renderer(self) -> bool:
        if self.model is None:
            return False
        dpr = self.devicePixelRatioF()
        w = max(64, min(int(self.width() * dpr), self.max_size[0]))
        h = max(48, min(int(self.height() * dpr), self.max_size[1]))
        w, h = w - w % 4, h - h % 2
        if self.renderer is not None and (self.renderer.width, self.renderer.height) == (w, h):
            return True
        self.release()
        g = self.model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, w), max(g.offheight, h)
        self.renderer = mujoco.Renderer(self.model, h, w)
        return True

    def render_now(self) -> None:
        if not self.enabled or self.model is None or not self.isVisible():
            self.update()
            return
        try:
            if not self._ensure_renderer():
                return
            if self.follow_body >= 0:
                p = self.data.xpos[self.follow_body]
                self.cam.lookat[:] = 0.85 * self.cam.lookat + 0.15 * np.array([p[0], p[1], p[2] + 0.12])
            r = self.renderer
            r.update_scene(self.data, camera=self.cam, scene_option=self.opt)
            if self.highlight_geoms:
                scn = r.scene
                for i in range(scn.ngeom):
                    g = scn.geoms[i]
                    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and g.objid in self.highlight_geoms:
                        g.rgba[:] = (1.0, 0.15, 0.85, 1.0)
                        g.emission = 0.9
            if self.overlay_fn is not None:
                try:
                    self.overlay_fn(r.scene)
                except Exception:
                    pass
            if self.hfield_upload is not None:
                try:
                    r._gl_context.make_current()
                    mujoco.mjr_uploadHField(self.model, r._mjr_context, self.hfield_upload)
                except Exception:
                    pass
                self.hfield_upload = None
            px = r.render()
            h, w, _ = px.shape
            self.image = QtGui.QImage(np.ascontiguousarray(px).data, w, h, 3 * w,
                                      QtGui.QImage.Format_RGB888).copy()
        except Exception as e:  # GL unavailable etc. -> keep app usable, explain and offer software rendering
            self.enabled = False
            self.release()
            self._show_failure(e)
        self.update()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#0b0d10"))
        if self.image is not None:
            p.drawImage(self.rect(), self.image)
        p.setPen(QtGui.QColor("#ffb066"))
        f = p.font()
        f.setPointSize(9)
        p.setFont(f)
        text = "\n".join(t for t in (self.label, self.overlay) if t)
        if text:
            p.drawText(self.rect().adjusted(8, 6, -8, -6), Qt.AlignLeft | Qt.AlignTop, text)
        if self.error and not (self.fail_panel is not None and self.fail_panel.isVisible()):
            p.setPen(QtGui.QColor("#ff6b6b"))
            p.drawText(self.rect().adjusted(8, 8, -8, -8),
                       (Qt.AlignCenter if not self.interactive else Qt.AlignBottom | Qt.AlignHCenter) | Qt.TextWordWrap,
                       self.error + ("  (View → Use software rendering)" if self.interactive else ""))
        p.end()

    # ---- mouse --------------------------------------------------------
    def _select(self, x: float, y: float):
        if self.renderer is None or self.model is None:
            return -1, -1, None
        aspect = self.width() / max(1, self.height())
        relx, rely = x / max(1, self.width()), (self.height() - y) / max(1, self.height())
        selpnt = np.zeros(3)
        geomid = np.zeros(1, dtype=np.int32)
        flexid = np.zeros(1, dtype=np.int32)
        skinid = np.zeros(1, dtype=np.int32)
        body = mujoco.mjv_select(self.model, self.data, self.opt, aspect, relx, rely, self.renderer.scene,
                                 selpnt, geomid, flexid, skinid)
        return int(body), int(geomid[0]), selpnt

    @safe_event
    def mousePressEvent(self, ev):
        self._press = ev.position()
        self._btn = ev.button()
        if self.interactive and ev.button() == Qt.LeftButton and ev.modifiers() & Qt.ControlModifier:
            self._pick_target(ev.position())

    def _pick_target(self, pos):
        b, g, pnt = self._select(pos.x(), pos.y())
        if g >= 0 and pnt is not None:
            self.targetPicked.emit(float(pnt[0]), float(pnt[1]))

    @safe_event
    def mouseDoubleClickEvent(self, ev):
        if not self.interactive:
            return
        b, g, _ = self._select(ev.position().x(), ev.position().y())
        self.bodySelected.emit(b, g)

    @safe_event
    def mouseMoveEvent(self, ev):
        if self._press is None or self.model is None or self.renderer is None:
            return
        pos = ev.position()
        if self.interactive and self._btn == Qt.LeftButton and ev.modifiers() & Qt.ControlModifier:
            self._pick_target(pos)
            return
        dx = (pos.x() - self._press.x()) / max(1, self.height())
        dy = (pos.y() - self._press.y()) / max(1, self.height())
        self._press = pos
        shift = bool(ev.modifiers() & Qt.ShiftModifier)
        if self._btn == Qt.LeftButton:
            act = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif self._btn == Qt.RightButton:
            act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
            self.follow_body = -1 if self.interactive else self.follow_body
        else:
            act = mujoco.mjtMouse.mjMOUSE_ZOOM
        move_camera(self.model, act, dx, dy, self.renderer.scene, self.cam)
        if not self.parent_is_running():
            self.render_now()

    @safe_event
    def mouseReleaseEvent(self, ev):
        self._press = None
        self._btn = None

    @safe_event
    def wheelEvent(self, ev):
        if self.model is None or self.renderer is None:
            return
        steps = ev.angleDelta().y() / 120.0
        move_camera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, 0.05 * steps, self.renderer.scene, self.cam)  # wheel up = closer
        if not self.parent_is_running():
            self.render_now()

    def parent_is_running(self) -> bool:
        w = self.window()
        return bool(getattr(w, "sim_running", False))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.fail_panel is not None and self.fail_panel.isVisible():
            self._place_fail_panel()
        if self.model is not None and self.enabled:
            QTimer.singleShot(0, self.render_now)


# ============================================================================
# Grid of viewports (up to 8 agents)
# ============================================================================
class GridViewer(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout_ = QtWidgets.QGridLayout(self)
        self.layout_.setSpacing(3)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.slots: List[Dict[str, Any]] = []

    def set_count(self, n: int) -> None:
        self.release()
        for s in self.slots:
            s["view"].setParent(None)
            s["view"].deleteLater()
        self.slots = []
        cols = 1 if n == 1 else 2 if n <= 4 else 4
        for i in range(n):
            v = MjViewport(self, interactive=False, label=f"Agent {i + 1}", max_size=(800, 600))
            self.layout_.addWidget(v, i // cols, i % cols)
            self.slots.append({"view": v, "model": None, "data": None, "version": None})

    def update_slot(self, i: int, state: dict, xml: Optional[str] = None, model=None, data=None) -> None:
        if i >= len(self.slots):
            return
        s = self.slots[i]
        try:
            if model is not None:
                if s["model"] is not model:
                    s["model"], s["data"] = model, data
                    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
                    s["view"].set_model(model, data, follow_body=bid)
            else:
                if xml is not None:
                    m = mujoco.MjModel.from_xml_string(xml)
                    d = mujoco.MjData(m)
                    s["model"], s["data"] = m, d
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
                    s["view"].set_model(m, d, follow_body=bid)
                if s["model"] is None or state is None:
                    return
                m, d = s["model"], s["data"]
                if len(state["qpos"]) != m.nq:
                    return
                d.qpos[:] = state["qpos"]
                d.mocap_pos[:] = state["mocap_pos"]
                if "hfield" in state and m.nhfield > 0 and len(state["hfield"]) == len(m.hfield_data):
                    m.hfield_data[:] = state["hfield"]
                    s["view"].hfield_upload = 0
                mujoco.mj_kinematics(m, d)
                mujoco.mj_camlight(m, d)
            if state is not None:
                s["view"].overlay = f"t={state.get('time', 0):.1f}s  tilt={state.get('tilt_deg', 0):.1f}°  " \
                                    f"R={state.get('return', 0):.0f}"
            s["view"].render_now()
        except Exception as e:
            s["view"].error = str(e)

    def release(self) -> None:
        for s in self.slots:
            s["view"].release()
            s["model"] = s["data"] = None


# ============================================================================
# Timeline recorder
# ============================================================================
class TimelineRecorder:
    def __init__(self, max_frames: int = 6000):
        self.frames: collections.deque = collections.deque(maxlen=max_frames)
        self._cache = None

    def clear(self):
        self.frames.clear()
        self._cache = None

    def add(self, t: float, qpos, mocap, vals: Dict[str, float]):
        self.frames.append({"t": t, "qpos": np.array(qpos), "mocap": np.array(mocap), "vals": vals})
        self._cache = None

    def __len__(self):
        return len(self.frames)

    def arrays(self) -> Dict[str, np.ndarray]:
        if self._cache is None:
            if not self.frames:
                self._cache = {"t": np.zeros(0)}
            else:
                keys = list(self.frames[-1]["vals"].keys())
                out = {"t": np.array([f["t"] for f in self.frames])}
                for k in keys:
                    out[k] = np.array([f["vals"].get(k, np.nan) for f in self.frames], dtype=float)
                self._cache = out
        return self._cache

    def to_csv(self, path: str) -> str:
        arr = self.arrays()
        keys = list(arr.keys())
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for i in range(len(arr["t"])):
                w.writerow([f"{arr[k][i]:.6g}" for k in keys])
        return path


# ============================================================================
# Telemetry + training plots
# ============================================================================
PLOT_ROWS = [
    ("Attitude [deg]", ["tilt_deg", "roll_deg", "pitch_deg", "yaw_deg"]),
    ("Wheel speed [rad/s]", ["cmd1", "cmd2", "cmd3", "enc1", "enc2", "enc3", "cmd_rads", "enc_vel_rads"]),
    ("Torque [N·m]", ["tq1", "tq2", "tq3", "motor_torque_nm", "torque_limit_nm"]),
    ("IMU gyro [rad/s] / ball", ["gx", "gy", "gz", "ball_speed_meas_rads", "ball_speed_pred_rads"]),
    ("Reward / slip / bench lag", ["reward", "target_dist", "slip_ratio", "lag_full_steps"]),
]


# fixed y-ranges for "Fixed scales" (row title -> (lo, hi)); the reward row always autoscales
FIXED_RANGES = {"Attitude [deg]": (-10, 10), "Wheel speed [rad/s]": (-45, 45), "Torque [N·m]": (-0.5, 0.5),
                "IMU gyro [rad/s] / ball": (-1.5, 1.5)}


class TelemetryPanel(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(8, 4, 8, 0)
        self.fixed = QtWidgets.QCheckBox("Fixed scales")
        self.fixed.setToolTip("Same y-range every time (tilt ±10°, wheel speed ±45 rad/s, torque ±0.5 N·m, gyro "
                              "±1.5 rad/s) instead of zooming in on whatever the signal does")
        self.fixed.toggled.connect(self.set_fixed_scales)
        top.addStretch(1)
        top.addWidget(self.fixed)
        lay.addLayout(top)
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw)
        self.plots, self.curves, self.cursors = [], {}, []
        self.legend: Dict[int, List[Tuple[str, str, bool]]] = {}
        prev = None
        for r, (title, keys) in enumerate(PLOT_ROWS):
            p = self.glw.addPlot(row=r, col=0)
            p.setTitle(title, size="9pt")
            p.showGrid(x=True, y=True, alpha=0.25)
            if prev is not None:
                p.setXLink(prev)
            if r == len(PLOT_ROWS) - 1:
                p.setLabel("bottom", "time [s]")
                p.getAxis("bottom").enableAutoSIPrefix(False)
            prev = p
            cur = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#ff3fd2", width=1.5))
            cur.setVisible(False)
            p.addItem(cur)
            self.plots.append((p, keys))
            self.cursors.append(cur)

    def refresh(self, arr: Dict[str, np.ndarray], live: bool, window_s: float = 10.0):
        t = arr.get("t", np.zeros(0))
        if len(t) == 0:
            for c in self.curves.values():
                c.setData([], [])
            return
        for p, keys in self.plots:
            ci = 0
            for k in keys:
                if k not in arr:
                    continue
                if (id(p), k) not in self.curves:
                    style = Qt.DashLine if k.startswith("cmd") else Qt.SolidLine
                    col = PLOT_PENS[(ci + (3 if k.startswith("enc") else 0)) % len(PLOT_PENS)]
                    pen = pg.mkPen(col, width=1.3, style=style)
                    self.curves[(id(p), k)] = p.plot([], [], pen=pen)
                    self.legend.setdefault(id(p), []).append((k, col, style == Qt.DashLine))
                    self._update_title(p)
                self.curves[(id(p), k)].setData(t, arr[k])
                ci += 1
        if live:
            self.plots[0][0].setXRange(max(0.0, t[-1] - window_s), t[-1] + 0.05, padding=0)
        for c in self.cursors:
            c.setVisible(not live)

    def _update_title(self, p):
        """Legend in the title line, so it never covers the curves."""
        title = next(t for t, _k in PLOT_ROWS if id(p) == id(self._plot_for(t)))
        keys = "&nbsp;&nbsp;".join(
            f"<span style='color:{c}'>{'╌╌' if dash else '──'}</span>&nbsp;{k}" for k, c, dash in self.legend[id(p)])
        p.setTitle(f"{title}&nbsp;&nbsp;&nbsp;<span style='font-size:7.5pt'>{keys}</span>", size="9pt")

    def _plot_for(self, title):
        for (p, _keys), (t, _k) in zip(self.plots, PLOT_ROWS):
            if t == title:
                return p
        return None

    def set_fixed_scales(self, on: bool):
        for (p, _keys), (title, _k) in zip(self.plots, PLOT_ROWS):
            rng = FIXED_RANGES.get(title)
            if on and rng:
                p.setYRange(*rng, padding=0)
                p.enableAutoRange(axis="y", enable=False)
            else:
                p.enableAutoRange(axis="y", enable=True)

    def set_cursor(self, t: float):
        for c in self.cursors:
            c.setValue(t)
            c.setVisible(True)

    def clear(self):
        for (pid, k), c in list(self.curves.items()):
            c.setData([], [])

    def apply_theme(self, theme: str):
        t = THEMES[theme]
        self.glw.setBackground(t["plot_bg"])
        for p, _ in self.plots:
            for ax in ("left", "bottom"):
                p.getAxis(ax).setPen(t["plot_fg"])
                p.getAxis(ax).setTextPen(t["plot_fg"])


class TrainingPlots(QtWidgets.QWidget):
    KEYS = [("return", "Episode return"), ("survival_s", "Survival time [s]"),
            ("mean_tilt_deg", "Mean tilt [deg]"), ("final_target_dist", "Waypoint distance [m]"),
            ("difficulty", "Curriculum difficulty (0 = nominal physics, 1 = full randomisation)")]

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.empty_lbl = QtWidgets.QLabel("No training data yet. Start a run in the Training tab (or the "
                                          "training setup wizard); one point is added per finished episode.")
        self.empty_lbl.setObjectName("muted")
        self.empty_lbl.setWordWrap(True)
        self.empty_lbl.setContentsMargins(10, 8, 10, 4)
        lay.addWidget(self.empty_lbl)
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw)
        self.data: Dict[str, List[float]] = {k: [] for k, _ in self.KEYS}
        self.steps: List[int] = []
        self.items = {}
        self.plots = []
        self.markers = []
        prev = None
        for r, (k, title) in enumerate(self.KEYS):
            p = self.glw.addPlot(row=r, col=0)
            p.setTitle(title, size="9pt")
            p.showGrid(x=True, y=True, alpha=0.25)
            if prev is not None:
                p.setXLink(prev)
            prev = p
            sc = p.plot([], [], pen=None, symbol="o", symbolSize=3, symbolBrush=(47, 164, 255, 90), symbolPen=None)
            ma = p.plot([], [], pen=pg.mkPen("#ff8a1f", width=2))
            self.items[k] = (sc, ma)
            self.plots.append(p)
        # when which randomisation is active (from the worker's curriculum / ramp messages)
        rp = self.glw.addPlot(row=len(self.KEYS), col=0)
        rp.showGrid(x=True, y=True, alpha=0.25)
        rp.setXLink(prev)
        rp.setYRange(0, 105, padding=0)
        rp.setLabel("bottom", "training steps")
        rp.getAxis("bottom").enableAutoSIPrefix(False)
        self.ramp_plot = rp
        self.ramp_lines = {}
        names = []
        for i, (key, label) in enumerate(RAMP_GROUPS + [("uncertainty", "Uncertainty ±%")]):
            col = PLOT_PENS[i % len(PLOT_PENS)]
            dash = key == "uncertainty"
            self.ramp_lines[key] = rp.plot([], [], pen=pg.mkPen(col, width=2 if not dash else 1.5,
                                                                 style=Qt.DashLine if dash else Qt.SolidLine))
            names.append(f"<span style='color:{col}'>{'╌╌' if dash else '──'}</span>&nbsp;{label.split(':')[0]}")
        rp.setTitle("Randomisation active [%]&nbsp;&nbsp;<span style='font-size:7pt'>" + "&nbsp; ".join(names)
                    + "</span>", size="9pt")
        self.plots.append(rp)
        self.level_hist: List[Tuple[int, Dict[str, float]]] = []
        self.unc_hist: List[Tuple[int, float]] = []
        self._dirty = False

    def set_task(self, bench_task: str = ""):
        """Relabel the plots for the stepper-bench / head-on-board tasks (same message keys, different meaning)."""
        unit = "rad/s" if bench_task == "speed" else "deg"
        titles = dict(self.KEYS)
        if bench_task == "head_board":
            titles.update(survival_s="Survival time [s] (full episode = did not fall / slide off)",
                          mean_tilt_deg="Head tilt on the board, episode mean [deg] (not the board angle)",
                          final_target_dist="Distance from the start position at episode end [m]")
        elif bench_task:
            titles.update(survival_s="Time until stall [s] (full episode = no lost steps)",
                          mean_tilt_deg=f"Mean tracking error [{unit}]",
                          final_target_dist=f"Final error [{unit}]")
        for p, (k, _t) in zip(self.plots, self.KEYS):
            p.setTitle(titles[k], size="9pt")

    def add_marker(self, timesteps: int, difficulty: Optional[float], text: str = ""):
        """Vertical line on every plot where the curriculum raised the difficulty (or uncertainty changed)."""
        color = "#b07cff" if difficulty is not None else "#ff5fa2"
        label = f"d={difficulty:.2f}" if difficulty is not None else text
        for p in self.plots:
            ln = pg.InfiniteLine(pos=timesteps, angle=90, movable=False,
                                 pen=pg.mkPen(color, width=1, style=Qt.DashLine),
                                 label=label if p is self.plots[0] else None,
                                 labelOpts={"position": 0.9 if difficulty is not None else 0.75, "color": color})
            p.addItem(ln)
            self.markers.append((p, ln))
        self._thin_marker_labels(float(max(self.steps)) if self.steps else float(timesteps))

    def add(self, msg: dict):
        self.steps.append(msg.get("timesteps", 0))
        for k, _ in self.KEYS:
            self.data[k].append(float(msg.get(k, np.nan)))
        self._dirty = True

    def add_levels(self, timesteps: int, levels: Dict[str, float]) -> None:
        self.level_hist.append((int(timesteps), dict(levels)))
        self._draw_levels()

    def add_uncertainty(self, timesteps: int, percent: float) -> None:
        self.unc_hist.append((int(timesteps), float(percent)))
        self._draw_levels()

    def _draw_levels(self, upto: Optional[int] = None) -> None:
        """Step lines: each value holds until the next change, extended to the newest training step."""
        end = max([upto or 0] + [t for t, _ in self.level_hist] + [t for t, _ in self.unc_hist] +
                  (self.steps[-1:] if self.steps else []))

        def steps_xy(pts):
            xs, ys = [], []
            for i, (t, v) in enumerate(pts):
                if i:
                    xs.append(t)
                    ys.append(ys[-1])
                xs.append(t)
                ys.append(v)
            if pts:
                xs.append(max(end, pts[-1][0]))
                ys.append(ys[-1])
            return xs, ys
        for key, _label in RAMP_GROUPS:
            xs, ys = steps_xy([(t, 100.0 * lv.get(key, 0.0)) for t, lv in self.level_hist])
            self.ramp_lines[key].setData(xs, ys)
        xs, ys = steps_xy(self.unc_hist)
        self.ramp_lines["uncertainty"].setData(xs, ys)

    def refresh(self):
        if not self._dirty or not self.steps:
            return
        self._draw_levels()
        self.empty_lbl.setVisible(False)
        x = np.array(self.steps, float)
        for k, _ in self.KEYS:
            y = np.array(self.data[k])
            sc, ma = self.items[k]
            sc.setData(x[-4000:], y[-4000:])
            n = min(50, len(y))
            if n >= 2:
                kern = np.ones(n) / n
                m = np.convolve(np.nan_to_num(y), kern, mode="valid")
                ma.setData(x[n - 1:], m)
        self._thin_marker_labels(float(x.max()) if len(x) else 0.0)
        self._dirty = False

    def _thin_marker_labels(self, x_max: float) -> None:
        """Hide marker labels that would sit on top of each other (difficulty raised in many small steps); the
        dashed lines all stay."""
        top = self.plots[0]
        labelled = sorted(((ln.value(), ln) for p, ln in self.markers if p is top and getattr(ln, "label", None)),
                          key=lambda t: t[0])
        vb = top.getViewBox()
        x0, x1 = vb.viewRange()[0]
        span = max(x1 - x0, x_max * 1.02, 1.0)
        gap = 60.0 * span / max(vb.width(), 100.0)          # at least 60 px between two labels
        last = -1e18
        for v, ln in labelled:
            keep = v - last >= gap
            ln.label.setVisible(keep)
            if keep:
                last = v

    def clear(self):
        self.steps = []
        self.level_hist, self.unc_hist = [], []
        for ln in self.ramp_lines.values():
            ln.setData([], [])
        self.empty_lbl.setVisible(True)
        self.data = {k: [] for k, _ in self.KEYS}
        for p, ln in self.markers:
            p.removeItem(ln)
        self.markers = []
        for sc, ma in self.items.values():
            sc.setData([], [])
            ma.setData([], [])

    def to_csv(self, path: str):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timesteps"] + [k for k, _ in self.KEYS])
            for i, s in enumerate(self.steps):
                w.writerow([s] + [self.data[k][i] for k, _ in self.KEYS])

    def apply_theme(self, theme: str):
        self.glw.setBackground(THEMES[theme]["plot_bg"])


# ============================================================================
# DistributionParameter editor widget
# ============================================================================
class DistributionWidget(QtWidgets.QWidget):
    changed = Signal()

    def __init__(self, dp: DistributionParameter, decimals: int = 4, parent=None, help_text: str = ""):
        super().__init__(parent)
        self.dp = dp
        self.help_text = help_text
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Constant", "Uniform", "Normal"])
        self.mode.setCurrentIndex(DIST_MODES.index(dp.mode) if dp.mode in DIST_MODES else 0)
        self.mode.setFixedWidth(88)
        lay.addWidget(self.mode)
        self.a = self._spin(decimals)
        self.b = self._spin(decimals)
        self.dash = QtWidgets.QLabel("–")
        self.dash.setObjectName("muted")
        lay.addWidget(self.a)
        lay.addWidget(self.dash)
        lay.addWidget(self.b)
        self.units = QtWidgets.QLabel(dp.units)
        self.units.setObjectName("muted")
        self.units.setMinimumWidth(24)
        lay.addWidget(self.units)
        self._load()
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.a.valueChanged.connect(self._store)
        self.b.valueChanged.connect(self._store)

    @staticmethod
    def _spin(decimals):
        s = QtWidgets.QDoubleSpinBox()
        s.setDecimals(decimals)
        s.setRange(-1e6, 1e6)
        s.setSingleStep(10 ** (-max(1, decimals - 2)))
        s.setKeyboardTracking(False)
        s.setObjectName("plain")      # stylesheet hides the arrows: typed values, the wheel still steps them
        s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        s.setMinimumWidth(52)
        return s

    def _load(self):
        self.a.blockSignals(True)
        self.b.blockSignals(True)
        m = self.dp.mode
        if m == "uniform":                       # min – max
            self.a.setPrefix("")
            self.b.setPrefix("")
            self.a.setValue(self.dp.low)
            self.b.setValue(self.dp.high)
            self.b.setVisible(True)
            self.dash.setVisible(True)
        elif m == "normal":
            self.a.setPrefix("μ ")
            self.b.setPrefix("σ ")
            self.a.setValue(self.dp.mean)
            self.b.setValue(self.dp.std)
            self.b.setVisible(True)
            self.dash.setVisible(False)
        else:
            self.a.setPrefix("")
            self.a.setValue(self.dp.value)
            self.b.setVisible(False)
            self.dash.setVisible(False)
        self.a.setToolTip({"uniform": "minimum", "normal": "mean μ"}.get(m, "value"))
        self.b.setToolTip({"uniform": "maximum", "normal": "standard deviation σ"}.get(m, ""))
        tip = f"{self.dp.describe()}  (clamped to [{self.dp.clamp_low:g}, {self.dp.clamp_high:g}])"
        self.setToolTip((self.help_text + "\n\n" if self.help_text else "") + "Current: " + tip +
                        "\nConstant / Uniform(min, max) / Normal(mean, std) - re-sampled at every episode reset.")
        self.a.blockSignals(False)
        self.b.blockSignals(False)

    def _mode_changed(self, i):
        nom = self.dp.nominal()
        self.dp.mode = DIST_MODES[i]
        if self.dp.mode == "constant":
            self.dp.value = nom
        elif self.dp.mode == "uniform" and self.dp.high <= self.dp.low:
            span = abs(nom) * 0.1 or 0.1
            self.dp.low, self.dp.high = nom - span, nom + span
        elif self.dp.mode == "normal":
            self.dp.mean = nom
            if self.dp.std <= 0:
                self.dp.std = abs(nom) * 0.05 or 0.01
        self._load()
        self.changed.emit()

    def _store(self):
        m = self.dp.mode
        if m == "uniform":
            self.dp.low, self.dp.high = self.a.value(), self.b.value()
        elif m == "normal":
            self.dp.mean, self.dp.std = self.a.value(), max(0.0, self.b.value())
        else:
            self.dp.value = self.a.value()
        self.setToolTip((self.help_text + "\n\n" if self.help_text else "") + "Current: " + self.dp.describe())
        self.changed.emit()


# ============================================================================
# Simple physics wrapper for imported custom models
# ============================================================================
class GenericSim:
    """Free physics for custom imports. When IMU + wheel joints are bound, it also builds
    the standard full observation vector so exported policies can be test-driven."""

    def __init__(self, xml: str, cfg: AppConfig):
        self.cfg = cfg
        self.xml = xml
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.model_version = 1
        self.dt_ctrl = cfg.robot.frame_skip * self.model.opt.timestep
        m = self.model
        self.has_imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat") >= 0
        self.n_motor = sum(1 for i in range(3) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor{i + 1}") >= 0)
        self.prev = np.zeros(3)
        mujoco.mj_forward(m, self.data)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def observe(self) -> np.ndarray:
        m, d = self.model, self.data
        if not self.has_imu:
            return np.zeros(20)
        a = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]
        q = d.sensordata[a("imu_quat"):a("imu_quat") + 4]
        rpy = np.array(quat_to_rpy(q))
        gyro = d.sensordata[a("imu_gyro"):a("imu_gyro") + 3]
        acc = d.sensordata[a("imu_accel"):a("imu_accel") + 3]
        ev, ep = np.zeros(3), np.zeros(3)
        for i in range(self.n_motor):
            j = m.actuator_trnid[i, 0]
            ev[i] = d.qvel[m.jnt_dofadr[j]]
            ep[i] = d.qpos[m.jnt_qposadr[j]]
        return np.concatenate([rpy, gyro, acc, ev, wrap_pi(ep), np.zeros(2), self.prev])

    def step(self, action: np.ndarray):
        a = np.zeros(3)
        a[:min(3, len(action))] = np.clip(action[:3], -1, 1)
        self.prev = a
        if self.n_motor:
            self.data.ctrl[:self.n_motor] = a[:self.n_motor] * self.cfg.robot.stepper_max_speed_rads
        for _ in range(self.cfg.robot.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def get_render_state(self):
        return {"qpos": self.data.qpos.copy(), "mocap_pos": self.data.mocap_pos.copy(), "time": self.data.time,
                "model_version": self.model_version}


# ============================================================================
# Form helpers
# ============================================================================
def fspin(value, lo, hi, step=0.01, decimals=3, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def mmspin(value_m, lo_m, hi_m, step_m=0.001, decimals=1):
    """Length field shown in mm; ``_bind`` stores it back in metres (property si_scale)."""
    s = fspin(value_m * 1000.0, lo_m * 1000.0, hi_m * 1000.0, step_m * 1000.0, decimals, "mm")
    s.setProperty("si_scale", 0.001)
    return s


def ispin(value, lo, hi, step=1, suffix=""):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    # long combo entries must not make a whole tab wider than its dock (that caused sideways scrolling)
    for cb in widget.findChildren(QtWidgets.QComboBox):
        cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(10)
    # one label column per tab: the fields of all groups start at the same x
    labels = []
    for fl in widget.findChildren(QtWidgets.QFormLayout):
        fl.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for r in range(fl.rowCount()):
            it = fl.itemAt(r, QtWidgets.QFormLayout.LabelRole)
            if it is not None and isinstance(it.widget(), QtWidgets.QLabel):
                labels.append(it.widget())
    if labels:
        wmax = min(175, max(lb.sizeHint().width() for lb in labels))
        for lb in labels:
            lb.setMinimumWidth(wmax)
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(widget)
    return sa


# ============================================================================
# Main window
# ============================================================================
MODEL_INDEX = {"validation_rig": 0, "bb8": 1, "custom": 2, "stepper_bench": 3, "head_board": 4}
HELP_DEFAULT = ("<span>Point at or click a field to see what it does here. Search finds a setting in any tab.</span>")


_NO_DEFAULT = object()


def _config_paths(cfg) -> Dict[int, tuple]:
    """id(sub-object) -> attribute path inside the config, for every dataclass / list element in it."""
    import dataclasses
    out: Dict[int, tuple] = {}

    def walk(o, path):
        if dataclasses.is_dataclass(o):
            out[id(o)] = path
            for f in dataclasses.fields(o):
                walk(getattr(o, f.name), path + (f.name,))
        elif isinstance(o, list):
            out.setdefault(id(o), path)
            for i, x in enumerate(o):
                walk(x, path + (i,))
    walk(cfg, ())
    return out


class NoWheelFilter(QtCore.QObject):
    """App-wide: the mouse wheel never changes a value (spin boxes, drop-downs, sliders). Values change only by
    typing or clicking the arrows; the wheel scrolls the panel underneath instead."""

    VALUE_WIDGETS = (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QAbstractSlider)

    def eventFilter(self, obj, ev):
        if ev.type() != QtCore.QEvent.Wheel or not isinstance(obj, QtWidgets.QWidget):
            return False
        w = obj
        for _ in range(3):                       # the event may arrive at the spin box's inner line edit
            if w is None:
                return False
            if isinstance(w, self.VALUE_WIDGETS) and not isinstance(w, QtWidgets.QScrollBar):
                break
            w = w.parentWidget()
        else:
            return False
        area = w.parentWidget()
        while area is not None and not isinstance(area, QtWidgets.QAbstractScrollArea):
            area = area.parentWidget()
        if area is not None:
            QtWidgets.QApplication.sendEvent(area.verticalScrollBar(), ev)
        return True                              # consumed: the value does not change


def fit_window_to_screen(w: QtWidgets.QWidget) -> None:
    """Shrink a window that is larger than its screen's free area (taskbar excluded) and move it inside."""
    scr = w.screen() or QtGui.QGuiApplication.primaryScreen()
    if scr is None or w.isMaximized() or w.isFullScreen():
        return
    avail = scr.availableGeometry()
    fr = w.frameGeometry()
    if avail.contains(fr):
        return
    dw, dh = fr.width() - w.width(), fr.height() - w.height()            # title bar and borders
    mn = w.minimumSizeHint().expandedTo(w.minimumSize())
    nw = max(min(w.width(), avail.width() - dw), min(mn.width(), avail.width() - dw))
    nh = max(min(w.height(), avail.height() - dh), min(mn.height(), avail.height() - dh))
    if (nw, nh) != (w.width(), w.height()):
        w.resize(nw, nh)
    fr = w.frameGeometry()
    x = min(max(fr.left(), avail.left()), avail.right() - fr.width() + 1)
    y = min(max(fr.top(), avail.top()), avail.bottom() - fr.height() + 1)
    w.move(max(x, avail.left()), max(y, avail.top()))


class FitToScreenFilter(QtCore.QObject):
    """App-wide: every dialog / window that opens is kept inside the screen's free area (not behind the
    taskbar). Windows on a small screen shrink; their content scrolls or squeezes."""

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Show and isinstance(obj, QtWidgets.QWidget) and obj.isWindow() \
                and obj.windowType() in (QtCore.Qt.Dialog, QtCore.Qt.Window, QtCore.Qt.Sheet) \
                and not isinstance(obj, QtWidgets.QMainWindow) \
                and QtGui.QGuiApplication.platformName() != "offscreen":     # popups / menus: Qt places them
            QtCore.QTimer.singleShot(0, lambda o=obj: _alive(o) and fit_window_to_screen(o))
        return False


ENCODER_CHOICES = (("i2c", 12, "AS5600 over I²C (one bus per encoder)"),
                   ("analog", 12, "AS5600 analog OUT → MCP3208 (12 bit, SPI)"),
                   ("analog", 10, "AS5600 analog OUT → MCP3008 (10 bit, SPI)"))
ENCODER_TIP = ("How the encoder angle reaches the Jetson.\n"
               "I²C: the AS5600 registers (12 bit). Its address is fixed (0x36): every encoder needs its own I²C bus.\n"
               "Analog: the AS5600 OUT pin (0–3.3 V = 0–360°) into an SPI ADC, because the Jetson has no analog "
               "inputs. Uses no I²C bus. The simulator then models the ADC's resolution and noise (a 10-bit ADC "
               "gives a 4× coarser angle step and a noisier speed).\n"
               "The Jetson runners read the same setting (robot_hw_config.json / --encoder analog).")


def encoder_combo(obj, on_change) -> QtWidgets.QComboBox:
    """Drop-down that sets obj.encoder_interface and obj.encoder_adc_bits."""
    cb = QtWidgets.QComboBox()
    for iface, bits, text in ENCODER_CHOICES:
        cb.addItem(text, (iface, bits))
    cur = (getattr(obj, "encoder_interface", "i2c"), int(getattr(obj, "encoder_adc_bits", 12)))
    idx = next((i for i, (f, b, _t) in enumerate(ENCODER_CHOICES)
                if f == cur[0] and (f == "i2c" or b == cur[1])), 0)
    cb.setCurrentIndex(idx)
    cb.setToolTip(ENCODER_TIP)

    def changed(i):
        iface, bits = cb.itemData(i)
        obj.encoder_interface = iface
        obj.encoder_adc_bits = bits
        on_change()
    cb.currentIndexChanged.connect(changed)
    return cb
