"""
main_gui.py
===========

BB-8 RL Suite & Deployment Studio - native PySide6 (Qt6) desktop application.

* Embedded MuJoCo OpenGL viewport (MuJoCo's own GL context renders off-screen and the
  frame is blitted into a native Qt widget -> no FBO/context sharing issues across
  Windows / Linux / macOS, no browser, no web server).
* Three execution modes: Single Interactive (60 FPS, mouse camera, live target
  dragging, 3D part selection), Parallel Visual Grid (up to 8 agents), Headless Turbo.
* Hardware resource governor (CPU-core %, RAM ceiling -> checkpoint).
* Model switcher: Validation Rig / Parametric BB-8 / Custom import (MJCF, URDF, STL, OBJ).
* Interactive part inspector with emissive highlight + live property & XML editor.
* Domain-randomisation editor (Constant / Uniform / Normal for every parameter).
* Training session controls (Start / Pause / Resume / Stop / Save / Load), live plots.
* Timeline scrubber synchronised with the 3D view and telemetry cursors.
* One-click exports: best .onnx, C++ policy (.cpp/.h), telemetry .csv, experiment .zip.
* ESC / "Reset & Kill Workers": immediate halt of all workers + optional factory reset.

Mouse (viewport): left-drag rotate, right-drag pan, wheel / middle-drag zoom,
double-click select part, Ctrl+click / Ctrl+drag set the live waypoint target.
"""
from __future__ import annotations

import multiprocessing

if __name__ == "__main__":
    # Frozen (PyInstaller .exe) child processes must be intercepted before Qt / torch are imported.
    multiprocessing.freeze_support()

import collections
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, QTimer, Signal

import render_setup
if __name__ == "__main__":
    render_setup.apply()          # software OpenGL must be chosen before mujoco picks its GL backend

import mujoco
import pyqtgraph as pg

from config_and_distributions import (APP_NAME, APP_VERSION, DIST_MODES, OBS_GROUPS, PLOT_PENS, THEMES, AppConfig,
                                      DistributionParameter, apply_ideal_preset, apply_robustness_preset,
                                      create_experiment_bundle, default_config, ensure_workspace, is_bench_task,
                                      make_stylesheet, task_workspace, timestamp, RAMP_GROUPS, RobustnessSchedule,
                                      group_level, all_group_levels)
from bb8_gym_env import BB8BalanceEnv, ValidationRigSim, quat_to_rpy, rpy_to_quat, wrap_pi
from mjcf_generator import import_custom_model, list_model_tree
from classical_controller import controller_from_config
from deployment_package import build_jetson_package
from gui_addons import (CAMERA_PRESETS, QUICK_START, ROW_TOOLTIPS, SHORTCUTS, CppGuideDialog, ExportCppDialog,
                        SensitivityDialog,
                        Overlays, PluginManagerDialog, VerificationDialog, apply_camera_preset, export_timeline_video,
                        render_offscreen, save_png, tooltip_for)
from cpp_guide import write_cpp_guide
from start_window import THUMB_FILE, StartWindow
from project import PROJECT_EXT, load_project, save_project
from training_console import TrainingConsole
from plugins import load_plugins
from bench_panel import BenchPanel
from friendly_errors import install_excepthook, show_error
from hardware_widgets import UploadDialog, WiringDialog
from robot_panel import RobotPanel
from stepper_bench import StepperBenchSim
from rl_onnx_cpp_engine import (PolicyRunner, PolicySnapshot, TrainingController, allowed_cores,
                                ensure_initial_policy, export_onnx, generate_cpp, load_onnx_snapshot,
                                load_session, process_tree_rss_mb, save_session)

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


# ============================================================================
# MuJoCo viewport widget
# ============================================================================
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

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.fail_panel is not None and self.fail_panel.isVisible():
            self._place_fail_panel()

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
        """Relabel the plots for the stepper-bench task (same message keys, different meaning)."""
        unit = "rad/s" if bench_task == "speed" else "deg"
        titles = dict(self.KEYS)
        if bench_task:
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
        self._dirty = False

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
MODEL_INDEX = {"validation_rig": 0, "bb8": 1, "custom": 2, "stepper_bench": 3}
HELP_DEFAULT = ("<span>Point at or click a field to see what it does here. Search finds a setting in any tab.</span>")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, cfg: Optional[AppConfig] = None):
        super().__init__()
        self.cfg = cfg or default_config()
        self.resize(1600, 980)
        ensure_workspace(self.cfg)
        self.trainer = TrainingController()
        self.recorder = TimelineRecorder(int(self.cfg.viewer.record_seconds * self.cfg.robot.control_hz))
        self.sim = None                    # BB8BalanceEnv | ValidationRigSim | StepperBenchSim | GenericSim
        self.bench_link = None             # stepper_bench.BenchSerial (survives config-UI rebuilds)
        self.sim_running = False           # the app opens paused: press Run Sim (or Space) to start
        self.scrubbing = False
        self._live_state = None
        self.policy: Optional[PolicyRunner] = None
        self.policy_source = "zero"
        self.rig_cmd = 0.0
        self.speed = 1.0
        self.grid_envs: List[BB8BalanceEnv] = []
        self.selected = (-1, -1)
        self.resume_path: Optional[str] = None
        self.loaded_session_dir: Optional[str] = None
        self.last_obs_full = np.zeros(20)
        self._acc = 0.0
        self._last_tick = time.perf_counter()
        self._last_plot = 0.0
        self._fps_frames, self._fps_t, self.fps = 0, time.perf_counter(), 0.0
        self._rebuild_timer = QTimer(self, singleShot=True, interval=250, timeout=self.rebuild_sim)

        self.settings = QtCore.QSettings("BB8RLSuite", "Studio")      # per PC: layout, theme, recent files only
        self.project_path: Optional[str] = None
        self.project_meta: dict = {}
        self.project_dirty = False
        self.overlays = Overlays()
        self._plugin_tabs: List[QtWidgets.QWidget] = []
        ensure_initial_policy(self.cfg)    # cold-start ONNX on startup
        self._build_ui()
        self._build_menus()
        self.viewport.overlay_fn = lambda scn: self.overlays.draw(
            scn, self.viewport.model, self.viewport.data, self.sim if isinstance(self.sim, BB8BalanceEnv) else None)
        self.apply_theme(self.cfg.viewer.theme)
        self._refresh_plugins(rebuild=False)
        self.rebuild_sim()
        self.set_mode(self.cfg.viewer.mode)
        i = self.policy_combo.findData("classical")       # start with a robot that balances out of the box
        self.policy_combo.setCurrentIndex(i)
        self.set_policy("classical")
        self._default_state = self.saveState()
        if self.settings.value("geometry"):
            self.restoreGeometry(self.settings.value("geometry"))
            self.restoreState(self.settings.value("state") or self._default_state)

        self.timer = QTimer(self, interval=16, timeout=self._tick, timerType=Qt.PreciseTimer)
        self.timer.start()
        self.poll_timer = QTimer(self, interval=100, timeout=self._poll_trainer)
        self.poll_timer.start()
        self.res_timer = QTimer(self, interval=2000, timeout=self._resource_monitor)
        self.res_timer.start()
        QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self, activated=self.emergency_reset,
                        context=Qt.ApplicationShortcut)
        QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Space), self, activated=self.toggle_sim)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+R"), self, activated=self.reset_episode)
        QtGui.QShortcut(QtGui.QKeySequence("Ctrl+P"), self, activated=self.manual_push)
        QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_F12), self, activated=self.screenshot)
        for i, name in enumerate(CAMERA_PRESETS):
            QtGui.QShortcut(QtGui.QKeySequence(f"Alt+{i + 1}"), self,
                            activated=lambda n=name: apply_camera_preset(self.viewport, n))
        self.log(f"Workspace: {os.path.abspath(self.cfg.workspace_dir)}")
        self.project_dirty = False
        self._update_title()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self._build_toolbar()
        # central: stacked single / grid / headless
        self.stack = QtWidgets.QStackedWidget()
        self.viewport = MjViewport(self, interactive=True)
        self.viewport.bodySelected.connect(self.on_body_selected)
        self.viewport.targetPicked.connect(self.on_target_picked)
        self.viewport.softwareRenderingRequested.connect(lambda: self.set_software_rendering(True))
        self.grid = GridViewer(self)
        self.headless_lbl = QtWidgets.QLabel("HEADLESS TURBO MODE\n\nOpenGL renderer disabled - physics & training "
                                             "run as fast as the CPU allows.\nPlots and logs keep updating.")
        self.headless_lbl.setAlignment(Qt.AlignCenter)
        self.headless_lbl.setWordWrap(True)
        self.headless_lbl.setStyleSheet("font-size: 18px; font-weight: 600;")
        self.grid_idle = QtWidgets.QLabel(
            "<h3>Nothing is training right now</h3>"
            "<p>The parallel grid shows the agents of a running training, live, one view per training "
            "environment.<br>Start a run in the Training tab (or the training setup wizard) and they appear here.</p>")
        self.grid_idle.setAlignment(Qt.AlignCenter)
        self.grid_idle.setWordWrap(True)
        self.grid_idle.setObjectName("muted")
        self.console = TrainingConsole()
        for w in (self.viewport, self.grid, self.headless_lbl, self.grid_idle, self.console):
            self.stack.addWidget(w)
        central = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(central)
        cl.setContentsMargins(4, 4, 4, 4)
        cl.setSpacing(4)
        cl.addWidget(self._build_train_banner())
        self.viewport_bar = self._build_viewport_bar()
        cl.addWidget(self.viewport_bar)
        cl.addWidget(self.stack, 1)
        self.timeline_w = self._build_timeline()
        cl.addWidget(self.timeline_w)
        self.setCentralWidget(central)

        # left dock: configuration
        self.left_dock = QtWidgets.QDockWidget("Configuration", self)
        self.left_dock.setObjectName("ConfigDock")
        self.left_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.left_dock.setMinimumWidth(430)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.left_dock)
        self._build_config_tabs()

        # right dock: telemetry, training curves, log
        self.right_dock = QtWidgets.QDockWidget("Telemetry && Training", self)
        self.right_dock.setObjectName("TelemetryDock")
        self.right_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.right_dock.setMinimumWidth(430)
        tabs = QtWidgets.QTabWidget()
        self.telemetry = TelemetryPanel()
        self.train_plots = TrainingPlots()
        self.log_box = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log_box.setMaximumBlockCount(5000)
        tabs.addTab(self.telemetry, "Live Telemetry")
        tabs.addTab(self.train_plots, "Training Progress")
        tabs.addTab(self.log_box, "Log")
        self.robot_panel = RobotPanel(self)
        rs = QtWidgets.QScrollArea()
        rs.setWidgetResizable(True)
        rs.setWidget(self.robot_panel)
        tabs.addTab(rs, "Robot (Jetson)")
        self._robot_tab = rs
        self.right_tabs = tabs
        self.right_dock.setWidget(tabs)
        self.addDockWidget(Qt.RightDockWidgetArea, self.right_dock)
        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------- menus
    def _build_menus(self):
        mb = self.menuBar()
        A = lambda text, fn, sc=None, tip="": self._action(text, fn, sc, tip)
        self._model_exports = getattr(self, "_model_exports", [])
        m = mb.addMenu("&File")
        m.addAction(A("&Start window…", self.show_start_window, "Ctrl+Shift+N",
                      "New model, or open a saved session from the session browser"))
        m.addAction(A("&New project (factory defaults)", self.new_config, "Ctrl+N"))
        m.addAction(A("&Open project…", self.open_preset, "Ctrl+O",
                      "A .bb8proj project file (older .json configuration presets open too)"))
        m.addAction(A("&Save project", self.save_project, "Ctrl+S",
                      "Everything about this robot and its training is saved in the project file"))
        m.addAction(A("Save project &as…", self.save_project_as, "Ctrl+Shift+S"))
        self.recent_menu = m.addMenu("Recent projects")
        self._update_recent_menu()
        m.addSeparator()
        m.addAction(A("&Training setup wizard (simulator)…", self.open_setup_wizard, "Ctrl+Shift+W",
                      "Step-by-step guided setup, Head CoM offset, robustness criteria, training & export"))
        m.addAction(A("Load wizard session…", self.load_wizard_session_dialog))
        m.addAction(A("Load training session…", self.load_session_dialog))
        m.addAction(A("Save training session…", self.save_session_dialog))
        m.addSeparator()
        ex = m.addMenu("&Export")
        for text, fn in (("Best policy (.onnx)", self.export_best_onnx), ("C++ policy (.cpp/.h)", self.export_cpp),
                         ("Telemetry (.csv)", self.export_csv), ("Experiment bundle (.zip)", self.export_bundle),
                         ("Jetson deployment package (.zip)", self.export_jetson_package),
                         ("Bench RL kit: XML + env + PPO scripts (.zip)", self.export_bench_kit),
                         ("Bench policy for the Jetson (C + JETGPIO runner)", self.export_bench_jetson_c),
                         ("Episode video (.mp4 / .gif)", self.export_video), ("Screenshot (.png)", self.screenshot)):
            act = A(text, fn)
            ex.addAction(act)
            if fn in (self.export_best_onnx, self.export_cpp, self.export_bundle):
                self._model_exports.append(act)
        m.addSeparator()
        m.addAction(A("&Quit", self.close, "Ctrl+Q"))
        v = mb.addMenu("&View")
        for key in ("single", "grid", "headless", "console"):
            v.addAction(self.mode_actions[key])
        v.addSeparator()
        v.addAction(A("Toggle dark / light theme", lambda: self.apply_theme(
            "light" if self.cfg.viewer.theme == "dark" else "dark")))
        cam = v.addMenu("Camera")
        for i, name in enumerate(CAMERA_PRESETS):
            cam.addAction(A(f"{name}\tAlt+{i + 1}", lambda n=name: apply_camera_preset(self.viewport, n)))
        ov = v.addMenu("Overlays")
        self.overlay_actions = {}
        for key, text in (("push", "Push / wind force arrows"), ("trail", "Ball trail"),
                          ("cog", "Centre-of-gravity markers"), ("velocity", "Ball velocity arrow"),
                          ("target_line", "Line to waypoint"), ("contacts", "Contact points && forces")):
            a = QtGui.QAction(text, self, checkable=True, checked=self.overlays.flags.get(key, False))
            a.toggled.connect(lambda on, k=key: self._set_overlay(k, on))
            ov.addAction(a)
            self.overlay_actions[key] = a
        v.addSeparator()
        self.software_action = QtGui.QAction("Use software rendering (restart)", self, checkable=True,
                                             checked=render_setup.STATE["mode"].startswith("software"))
        self.software_action.setStatusTip("Draw the 3D view on the CPU - for Remote Desktop, virtual machines and "
                                          "missing / old graphics drivers")
        self.software_action.triggered.connect(lambda on: self.set_software_rendering(on))
        v.addAction(self.software_action)
        v.addAction(A("Reset window layout", lambda: self.restoreState(self._default_state)))
        t = mb.addMenu("&Tools")
        t.addAction(A("&Training setup wizard (simulator)…", self.open_setup_wizard, None,
                      "Guided step-by-step robot setup, Head CoM offset, robustness criteria & training"))
        t.addAction(A("Hardware &bring-up wizard (real robot)…", self.open_bringup_wizard, "Ctrl+B",
                      "Step by step from the first motor test to the first balance on the real robot"))
        t.addAction(A("&Sensitivity report…", self.open_sensitivity, None,
                      "Which measured values matter: change one at a time by ±x % and see how the controller copes"))
        t.addAction(A("Real-world &verification examples…", self.open_verification, None,
                      "Quick real-robot experiments with simulator predictions"))
        t.addAction(A("Robot (Jetson) connection", lambda: self.right_tabs.setCurrentWidget(self._robot_tab)))
        t.addAction(A("Upload Arduino bench sketch…", lambda: UploadDialog(
            self, self.cfg.bench.serial_port, on_error=self.error).exec()))
        t.addAction(A("&Plugin Manager…", self.open_plugin_manager))
        self.plugin_menu = t.addMenu("Plugins")
        t.addSeparator()
        t.addAction(A("Open workspace folder", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(os.path.abspath(self.cfg.workspace_dir)))))
        h = mb.addMenu("&Help")
        h.addAction(A("&Quick start", lambda: self._html_dialog("Quick start", QUICK_START), "F1"))
        h.addAction(A("&Keyboard && mouse shortcuts", self.show_shortcuts))
        h.addAction(A("&Wiring diagrams…", lambda: WiringDialog(self, "robot").exec()))
        h.addAction(A("Using the &C++ policy in your own code…", self.show_cpp_guide, None,
                      "Every input and output of the exported policy, with an example program"))
        h.addAction(A("&About", lambda: QtWidgets.QMessageBox.about(
            self, APP_NAME, f"<b>{APP_NAME}</b> v{APP_VERSION}<br>MuJoCo {mujoco.__version__} · "
                            f"PySide6 · Stable-Baselines3 · ONNX<br>3D rendering: {render_setup.STATE['mode']} "
                            f"({render_setup.STATE['detail']})<br>Settings are stored per user; "
                            f"File → New restores factory defaults.")))

    def _action(self, text, fn, shortcut=None, tip=""):
        a = QtGui.QAction(text, self)
        a.triggered.connect(lambda *_: fn())
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        if tip:
            a.setStatusTip(tip)
        return a

    def _set_overlay(self, key: str, on: bool):
        self.overlays.flags[key] = on
        if key == "contacts":
            self.overlays.apply_option_flags(self.viewport.opt)
        if hasattr(self, "overlay_pills") and key in self.overlay_pills:
            b = self.overlay_pills[key]
            if b.isChecked() != on:
                b.blockSignals(True)
                b.setChecked(on)
                b.blockSignals(False)
        if hasattr(self, "overlay_actions") and key in self.overlay_actions:
            a = self.overlay_actions[key]
            if a.isChecked() != on:
                a.blockSignals(True)
                a.setChecked(on)
                a.blockSignals(False)
        self.viewport.render_now()

    def _html_dialog(self, title: str, html: str):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle(title)
        d.resize(720, 520)
        lay = QtWidgets.QVBoxLayout(d)
        tb = QtWidgets.QTextBrowser()
        tb.setHtml(html)
        tb.setOpenExternalLinks(True)
        lay.addWidget(tb)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        d.exec()

    def show_shortcuts(self):
        rows = "".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in SHORTCUTS)
        self._html_dialog("Keyboard & mouse", f"<h3>Shortcuts</h3><table cellpadding=4>{rows}</table>")

    # ------------------------------------------------- presets / settings
    def _presets_dir(self) -> str:
        d = os.path.join(os.path.abspath(self.cfg.workspace_dir), "presets")
        os.makedirs(d, exist_ok=True)
        return d

    def _projects_dir(self) -> str:
        d = os.path.join(os.path.abspath(self.cfg.workspace_dir), "projects")
        os.makedirs(d, exist_ok=True)
        return d

    # ---- project file state: what is open, unsaved changes
    def project_name(self) -> str:
        return (self.project_meta or {}).get("name") or (
            os.path.splitext(os.path.basename(self.project_path))[0] if self.project_path else "Untitled project")

    def mark_dirty(self, dirty: bool = True) -> None:
        if getattr(self, "_loading_project", False):
            return
        self.project_dirty = dirty
        self._update_title()

    def _update_title(self) -> None:
        base = f"{self.project_name()}{' *' if getattr(self, 'project_dirty', False) else ''}  -  {APP_NAME}"
        self._title_base = base
        frac = getattr(self, "_title_frac", None)
        self.setWindowTitle(base if frac is None else f"{base}  -  Training {100 * frac:.0f} %")

    def maybe_save_changes(self, what: str = "continue") -> bool:
        """Ask before unsaved project changes are lost. False = the user cancelled."""
        if not getattr(self, "project_dirty", False):
            return True
        if QtGui.QGuiApplication.platformName() == "offscreen":     # tests / headless: nobody to ask
            return True
        r = QtWidgets.QMessageBox.question(
            self, "Unsaved changes", f"Save the changes to “{self.project_name()}” before you {what}?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Save)
        if r == QtWidgets.QMessageBox.Cancel:
            return False
        if r == QtWidgets.QMessageBox.Save:
            return self.save_project()
        return True

    def save_project(self, *_) -> bool:
        if not self.project_path:
            return self.save_project_as()
        try:
            save_project(self.project_path, self.cfg, self.project_name(), (self.project_meta or {}).get("notes", ""))
        except Exception as e:
            self.error(e, "saving the project")
            return False
        self._add_recent(self.project_path)
        self._save_thumbnail(os.path.dirname(os.path.abspath(self.project_path)),
                             os.path.basename(self.project_path) + ".png")      # picture for the start window
        self.mark_dirty(False)
        self.log(f"Project saved -> {self.project_path}")
        self.statusBar().showMessage(f"Saved {self.project_path}", 4000)
        return True

    def save_project_as(self, *_) -> bool:
        start = self.project_path or os.path.join(self._projects_dir(), "my_robot" + PROJECT_EXT)
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project as", start,
                                                     f"BB-8 project (*{PROJECT_EXT})")
        if not p:
            return False
        if not p.endswith(PROJECT_EXT):
            p += PROJECT_EXT
        self.project_path = p
        self.project_meta = {**(self.project_meta or {}), "name": os.path.splitext(os.path.basename(p))[0]}
        return self.save_project()

    def new_config(self, *_):
        if not self.maybe_save_changes("start a new project"):
            return
        self._replace_config(default_config(), "new project (factory defaults)")
        self.project_path, self.project_meta = None, {}
        self.resume_path = self.loaded_session_dir = None
        self.mark_dirty(False)

    def _replace_config(self, cfg: AppConfig, what: str):
        theme, ws = self.cfg.viewer.theme, self.cfg.workspace_dir
        self.cfg = cfg
        self.cfg.viewer.theme, self.cfg.workspace_dir = theme, ws
        self._rebuild_config_ui()
        self._refresh_plugins(rebuild=False)
        self.rebuild_sim()
        self.log(f"Configuration loaded: {what}")

    def save_preset(self, *_):          # old name, kept for plugins / scripts
        return self.save_project_as()

    def open_preset(self, path: Optional[str] = None):
        """Open a project (.bb8proj) or an older configuration preset (.json)."""
        if isinstance(path, bool):
            path = None
        if not self.maybe_save_changes("open another project"):
            return
        p = path or QtWidgets.QFileDialog.getOpenFileName(
            self, "Open project", self._projects_dir(),
            f"BB-8 project (*{PROJECT_EXT});;Configuration preset (*.json);;All files (*)")[0]
        if not p:
            return
        try:
            cfg, meta = load_project(p, base=self.cfg)
        except Exception as e:
            self.error(e, "opening the project")
            return
        self._loading_project = True
        try:
            self._replace_config(cfg, os.path.basename(p))
        finally:
            self._loading_project = False
        # an old .json preset becomes a project when it is saved (Save asks for a .bb8proj name)
        self.project_path = None if meta.get("legacy") else p
        self.project_meta = meta
        self.resume_path = self.loaded_session_dir = None
        self._add_recent(p)
        self.mark_dirty(False)

    def _recent_projects(self) -> List[str]:
        v = self.settings.value("recent_projects") or []
        return [v] if isinstance(v, str) else [x for x in v if x]

    def _add_recent(self, p: str):
        rec = [x for x in self._recent_projects() if os.path.abspath(x) != os.path.abspath(p)]
        self.settings.setValue("recent_projects", [p] + rec[:9])
        self._update_recent_menu()

    def _update_recent_menu(self):
        self.recent_menu.clear()
        rec = [x for x in self._recent_projects() if os.path.isfile(x)]
        for p in rec:
            self.recent_menu.addAction(self._action(os.path.basename(p), lambda p=p: self.open_preset(p)))
        self.recent_menu.setEnabled(bool(rec))

    def config_applied_externally(self, msg: str):
        """Called by dialogs (verification 'apply') after changing self.cfg."""
        self.mark_dirty()
        self._rebuild_config_ui()
        self.rebuild_sim()
        self.log("Configuration updated: " + msg.replace("\n", "; "))

    # ------------------------------------------------------------ plugins
    def _refresh_plugins(self, rebuild: bool = True):
        reg = load_plugins(self.cfg, force=True)
        for e in reg.errors:
            self.log(e)
        for w in self._plugin_tabs:
            i = self.right_tabs.indexOf(w)
            if i >= 0:
                self.right_tabs.removeTab(i)
            w.deleteLater()
        self._plugin_tabs = []
        for h in reg.panels:
            try:
                w = h.fn(self)
                self.right_tabs.addTab(w, f"{h.name}")
                self._plugin_tabs.append(w)
            except Exception as e:
                self.log(f"Plugin panel '{h.name}' failed: {e}")
        self.plugin_menu.clear()
        for h in reg.actions:
            self.plugin_menu.addAction(self._action(h.name, lambda h=h: h.fn(self)))
        self.plugin_menu.setEnabled(bool(reg.actions))
        if hasattr(self, "policy_combo"):
            for i in reversed(range(self.policy_combo.count())):
                if str(self.policy_combo.itemData(i)).startswith("plugin:"):
                    self.policy_combo.removeItem(i)
            for name in reg.controllers:
                self.policy_combo.insertItem(self.policy_combo.count() - 1, f"Plugin: {name}", f"plugin:{name}")
        if reg.loaded:
            self.log("Plugins loaded: " + ", ".join(p.get("name", p["file"]) for p in reg.loaded))
        if rebuild:
            self.rebuild_sim()

    def open_plugin_manager(self):
        d = PluginManagerDialog(self)
        if d.exec() == QtWidgets.QDialog.Accepted:
            self._refresh_plugins(rebuild=True)

    def open_verification(self):
        VerificationDialog(self).exec()

    # ------------------------------------------------ screenshot / video
    def screenshot(self):
        if self.viewport.model is None:
            return
        out = os.path.join(os.path.abspath(self.cfg.workspace_dir), "exports", f"screenshot_{timestamp()}.png")
        try:
            img = render_offscreen(self.viewport.model, self.viewport.data, self.viewport.cam, 1920, 1080,
                                   self.viewport.opt, self.viewport.overlay_fn)
            save_png(img, out)
            self.log(f"Screenshot -> {out}")
            self.statusBar().showMessage(f"Screenshot saved: {out}", 6000)
        except Exception as e:
            self.error(e, "taking a screenshot")

    def export_video(self):
        if len(self.recorder) < 5 or self.viewport.model is None:
            QtWidgets.QMessageBox.information(self, "Video", "Run the simulation first - the video is rendered from "
                                                             "the recorded timeline (last "
                                                             f"{self.cfg.viewer.record_seconds:.0f} s).")
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export episode video", os.path.join(os.path.abspath(self.cfg.workspace_dir), "exports",
                                                       f"bb8_episode_{timestamp()}.mp4"), "MP4 video (*.mp4);;GIF (*.gif)")
        if not p:
            return
        was_running = self.sim_running
        if was_running:
            self.toggle_sim()
        frames = list(self.recorder.frames)
        dlg = QtWidgets.QProgressDialog("Rendering video…", "Cancel", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)

        def progress(k, n):
            dlg.setMaximum(n)
            dlg.setValue(k)
            QtWidgets.QApplication.processEvents()
            return not dlg.wasCanceled()
        try:
            out = export_timeline_video(self.viewport.model, frames, self.viewport.cam, p, fps=30, size=(1280, 720),
                                        opt=self.viewport.opt, follow_body=self.viewport.follow_body,
                                        progress=progress, overlay_flags=self.overlays.flags)
            self.log(f"Video -> {out}")
            QtWidgets.QMessageBox.information(self, "Video exported", out)
        except Exception as e:
            self.error(e, "exporting the video")
        finally:
            dlg.close()
            if was_running:
                self.toggle_sim()

    def export_bench_jetson_c(self):
        """Trained bench network as plain C + the JETGPIO runner (deployment_jetson/bench_jetson)."""
        import bench_c_export as BX
        from rl_onnx_cpp_engine import build_cold_start_snapshot
        bc = self.cfg.copy()
        bc.model_type = "stepper_bench"
        pol = os.path.join(task_workspace(bc), "best_policy.onnx")
        try:
            if os.path.isfile(pol):
                snap = BX.load_policy(pol)
                what = f"your trained network ({pol})"
            else:
                if QtWidgets.QMessageBox.question(
                        self, "No trained bench network",
                        "No trained bench network yet. Export with an untrained placeholder network? The runner then "
                        "only makes sense with --controller ramp (the hand-written baseline).") \
                        != QtWidgets.QMessageBox.Yes:
                    return
                snap = build_cold_start_snapshot(bc)
                what = "an UNTRAINED placeholder network (use --controller ramp)"
            ec = BX.cfg_for_snapshot(snap, bc)
            out = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder",
                                                             os.path.join(os.path.abspath(self.cfg.workspace_dir),
                                                                          "exports"))
            if not out:
                return
            d = BX.build_jetson_bench_c(snap, ec, out)
        except Exception as e:
            self.error(e, "exporting the bench policy as C")
            return
        self.log(f"Bench policy (C) -> {d}")
        QtWidgets.QMessageBox.information(
            self, "Exported for the Jetson",
            f"{d}\n\nContains {what} as bench_policy.c/.h ({ec.bench_rl.task} task, trained for "
            f"{ec.bench.microsteps} microsteps), bench_policy_runner.c, Makefile and README.md.\n\nOn the Jetson: "
            f"make, then sudo ./bench_policy_runner --mode test-encoder, sudo ./bench_policy_runner --mode "
            f"test-motor, and sudo ./bench_policy_runner (see README.md).")

    def export_bench_kit(self):
        """Everything to train your own PPO on the stepper bench outside the app (see diy_ppo/README.md)."""
        import bench_rl_env
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Kit output folder",
                                                         os.path.join(os.path.abspath(self.cfg.workspace_dir), "exports"))
        if not out:
            return
        try:
            z = bench_rl_env.build_diy_kit(self.cfg, out)
        except Exception as e:
            self.error(e, "building the bench RL kit")
            return
        self.log(f"Bench RL kit -> {z}")
        QtWidgets.QMessageBox.information(
            self, "Bench RL kit exported",
            f"{z}\n\nContains stepper_bench.xml (+ validation_rig.xml, bb8_robot.xml), the bench environment with "
            f"the stepper step-loss physics, PPO from scratch (ppo_minimal.py), the Stable-Baselines3 version, an "
            f"XML-only environment and a README. Your current bench settings are included (bench_config.json).")

    def export_jetson_package(self):
        ws = os.path.abspath(self.cfg.workspace_dir)
        policy = None
        for name in ("best_policy", "bc_policy"):
            if os.path.isfile(os.path.join(ws, name + ".onnx")):
                policy = os.path.join(ws, name + ".onnx")
                break
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Package output folder", os.path.join(ws, "exports"))
        if not out:
            return
        token = str(self.settings.value("jetson/token", "") or "")
        if not token:                    # one access key per installation, reused by every package
            import secrets
            token = secrets.token_urlsafe(9)
            self.settings.setValue("jetson/token", token)
            self.robot_panel.token.setText(token)
        try:
            z = build_jetson_package(self.cfg, out, policy, os.path.splitext(policy)[0] + ".json" if policy else None,
                                     agent_token=token)
        except Exception as e:
            self.error(e, "building the Jetson package")
            return
        self.log(f"Jetson package -> {z}")
        QtWidgets.QMessageBox.information(
            self, "Jetson package exported",
            f"{z}\n\nContains: generated robot_hw_config.json, "
            f"{'RL policy ' + os.path.basename(policy) if policy else 'NO RL policy yet (train first)'}, classical "
            f"controller, Arduino firmware, Python + C++ runners, the robot agent and DEPLOY.md.\n\n"
            f"On the Jetson: unzip, cd bb8_jetson, python3 jetson_agent.py - then connect in the tab "
            f"'Robot (Jetson)'. The access key is already filled in.")

    def _build_toolbar(self):
        tb = self.addToolBar("Main")
        tb.setObjectName("MainToolbar")
        tb.setMovable(False)
        tb.addWidget(QtWidgets.QLabel(" Mode: "))
        self.mode_group = QtGui.QActionGroup(self)
        self.mode_actions = {}
        for key, text, tip in (("single", "3D view", "One robot at up to 60 FPS: mouse camera, picking, inspector"),
                               ("grid", "Agent grid", "Watch up to 8 training agents learning live (3D)"),
                               ("headless", "Headless", "Renderer off, maximum training speed"),
                               ("console", "Console", "Training console: live data of every training agent and an "
                                                      "event feed - no 3D rendering, light on the PC")):
            a = QtGui.QAction(text, self, checkable=True, toolTip=tip)
            a.triggered.connect(lambda _=False, k=key: self.set_mode(k))
            self.mode_group.addAction(a)
            tb.addAction(a)
            self.mode_actions[key] = a
        self.grid_count = ispin(self.cfg.viewer.grid_count, 1, 8, suffix="agents")
        self.grid_count.valueChanged.connect(self._grid_count_changed)
        tb.addWidget(self.grid_count)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel(" Model: "))
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItems(["Validation Rig (1 motor)", "Parametric BB-8 Ballbot", "Custom Import…",
                                   "Stepper Bench (motor + encoder)"])
        self.model_combo.setCurrentIndex(MODEL_INDEX.get(self.cfg.model_type, 1))
        self.model_combo.activated.connect(self._model_changed)
        tb.addWidget(self.model_combo)
        tb.addAction(QtGui.QAction("Import…", self, triggered=self.import_model))
        tb.addSeparator()
        self.play_act = QtGui.QAction("▶ Run sim", self, triggered=self.toggle_sim)
        tb.addAction(self.play_act)
        tb.widgetForAction(self.play_act).setObjectName("important")
        tb.addAction(QtGui.QAction("Reset episode", self, triggered=self.reset_episode))
        tb.addAction(QtGui.QAction("Push", self, triggered=self.manual_push, toolTip="Apply a random push to the head"))
        tb.addSeparator()
        wiz_btn = QtWidgets.QPushButton("Training setup wizard")
        wiz_btn.setToolTip("Guided step-by-step setup: robot geometry, Head CoM offset, robustness criteria, training & export (Ctrl+Shift+W)")
        wiz_btn.clicked.connect(self.open_setup_wizard)
        tb.addWidget(wiz_btn)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        spacer.setStyleSheet("background: transparent;")      # not a dark box in the toolbar
        tb.addWidget(spacer)
        kill = QtWidgets.QPushButton("Reset && kill workers (Esc)")
        kill.setObjectName("danger")
        kill.clicked.connect(self.emergency_reset)
        tb.addWidget(kill)
        # resource governor + theme live in the status bar (one toolbar row = more room for the 3D view)
        sb = self.statusBar()
        gov = QtWidgets.QWidget()
        gl = QtWidgets.QHBoxLayout(gov)
        gl.setContentsMargins(0, 0, 4, 0)
        gl.setSpacing(6)
        self.res_label = QtWidgets.QLabel("RAM -- | CPU --")
        self.res_label.setObjectName("muted")
        self.res_label.setMinimumWidth(265)
        gl.addWidget(self.res_label)
        lbl = QtWidgets.QLabel("CPU limit")
        lbl.setObjectName("muted")
        gl.addWidget(lbl)
        self.cpu_combo = QtWidgets.QComboBox()
        self.cpu_combo.addItems(["25%", "50%", "75%", "100%"])
        self.cpu_combo.setCurrentText(f"{self.cfg.resources.cpu_percent}%")
        self.cpu_combo.currentTextChanged.connect(self._cpu_changed)
        self.cpu_combo.setToolTip("Resource governor: share of CPU cores the training workers may use")
        gl.addWidget(self.cpu_combo)
        lbl = QtWidgets.QLabel("RAM ceiling")
        lbl.setObjectName("muted")
        gl.addWidget(lbl)
        self.ram_spin = fspin(self.cfg.resources.ram_ceiling_percent, 10, 99, 1, 0, "%")
        self.ram_spin.valueChanged.connect(lambda v: setattr(self.cfg.resources, "ram_ceiling_percent", v))
        self.ram_spin.setToolTip("Above this RAM use the training worker saves a checkpoint and pauses")
        gl.addWidget(self.ram_spin)
        self.theme_btn = QtWidgets.QPushButton("Light theme")
        self.theme_btn.setCheckable(True)
        self.theme_btn.clicked.connect(lambda: self.apply_theme("light" if self.cfg.viewer.theme == "dark" else "dark"))
        gl.addWidget(self.theme_btn)
        sb.addPermanentWidget(gov)

    def _build_train_banner(self) -> QtWidgets.QWidget:
        """Shown above the 3D view while a training run is active (and once when it ends): what it is doing,
        how far it is, and the buttons to look at it or stop it."""
        b = QtWidgets.QFrame()
        b.setObjectName("trainBanner")
        lay = QtWidgets.QGridLayout(b)
        lay.setContentsMargins(12, 7, 10, 7)
        lay.setHorizontalSpacing(12)
        lay.setVerticalSpacing(4)
        self.tb_state = QtWidgets.QLabel("Training")
        self.tb_state.setObjectName("trainState")
        self.tb_numbers = QtWidgets.QLabel("")
        self.tb_numbers.setObjectName("trainNumbers")
        self.tb_numbers.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.tb_detail = QtWidgets.QLabel("")
        self.tb_detail.setObjectName("muted")
        for lb in (self.tb_numbers, self.tb_detail):     # wrap instead of widening the window
            lb.setWordWrap(True)
            lb.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.tb_bar = QtWidgets.QProgressBar()
        self.tb_bar.setRange(0, 1000)
        self.tb_bar.setTextVisible(False)
        self.tb_bar.setFixedHeight(8)
        self.tb_show = QtWidgets.QPushButton("Training console")
        self.tb_show.setToolTip("Live data of every training agent, their random draws and an event feed "
                                "(no 3D rendering). Training curves: Telemetry & Training dock → Training Progress.")
        self.tb_show.clicked.connect(self.toggle_console)
        self.tb_pause = QtWidgets.QPushButton("Pause training")
        self.tb_pause.clicked.connect(self._banner_pause_resume)
        self.tb_stop = QtWidgets.QPushButton("Stop training")
        self.tb_stop.setObjectName("important")
        self.tb_stop.clicked.connect(self.stop_training)
        self.tb_close = QtWidgets.QPushButton("Dismiss")
        self.tb_close.clicked.connect(lambda: b.setVisible(False))
        lay.addWidget(self.tb_state, 0, 0)
        lay.addWidget(self.tb_numbers, 0, 1)
        lay.setColumnStretch(1, 1)
        for i, w_ in enumerate((self.tb_show, self.tb_pause, self.tb_stop, self.tb_close)):
            lay.addWidget(w_, 0, 2 + i, 2, 1)
        lay.addWidget(self.tb_bar, 1, 0, 1, 2)
        lay.addWidget(self.tb_detail, 2, 0, 1, 6)
        b.setVisible(False)
        self.train_banner = b
        self._tb = {"t0": None, "episodes": 0, "eval": "", "paused": False}
        return b

    def set_training_highlight(self, on: bool) -> None:
        """While a model trains, everything that belongs to that run gets the banner's orange outline."""
        self._training_highlight = on
        for gb in self.findChildren(QtWidgets.QGroupBox):
            if gb.property("trainingRole"):
                gb.setProperty("training", "true" if on else "false")
                gb.style().unpolish(gb)
                gb.style().polish(gb)
        col = QtGui.QColor(THEMES[self.cfg.viewer.theme]["accent"]) if on else QtGui.QColor()
        for tabs, page in ((self.right_tabs, self.train_plots), (self.cfg_tabs, None)):
            i = tabs.indexOf(page) if page is not None else next(
                (k for k in range(tabs.count()) if tabs.tabText(k) == "Training"), -1)
            if i >= 0:
                tabs.tabBar().setTabTextColor(i, col)
        self.grid.setProperty("training", "true" if on else "false")
        self.grid.setStyleSheet(f"GridViewer {{ border: 2px solid {THEMES[self.cfg.viewer.theme]['accent']}; }}"
                                if on else "")

    def _banner_start(self, what: str):
        self._tb = {"t0": time.time(), "episodes": 0, "eval": "", "paused": False, "what": what}
        self.train_banner.setProperty("paused", "false")
        self.tb_state.setText("Training")
        self.tb_numbers.setText("starting the training worker…")
        self.tb_detail.setText(what)
        self.tb_bar.setValue(0)
        self.tb_pause.setText("Pause training")
        for w_ in (self.tb_pause, self.tb_stop):
            w_.setVisible(True)
        self.tb_close.setVisible(False)
        self.train_banner.setVisible(True)
        self._set_title_progress(0.0)
        self.set_training_highlight(True)

    def _banner_status(self, m: dict):
        if not self._tb.get("t0"):
            return
        state = str(m.get("state", ""))
        ts = int(m.get("timesteps", 0))
        total = int(m.get("total") or getattr(self, "_train_total", 0) or 0)
        paused = state == "paused"
        if paused != self._tb["paused"]:
            self._tb["paused"] = paused
            self.train_banner.setProperty("paused", "true" if paused else "false")
            self.train_banner.style().unpolish(self.train_banner)
            self.train_banner.style().polish(self.train_banner)
            self.tb_pause.setText("Resume training" if paused else "Pause training")
        if state.startswith("warm-start"):
            self.tb_state.setText("Warm start")
            self.tb_numbers.setText(state.split(":", 1)[-1].strip().capitalize() + "  (copies the classical "
                                    "controller before reinforcement learning starts)")
            self.tb_bar.setRange(0, 0)                       # busy indicator: no step count yet
            return
        self.tb_bar.setRange(0, 1000)
        frac = ts / total if total else 0.0
        self.tb_bar.setValue(int(1000 * min(1.0, frac)))
        self.tb_state.setText("Paused" if paused else ("Stopping" if state == "stopped" else "Training"))
        parts = [f"{ts:,} / {total:,} steps ({100 * frac:.0f} %)" if total else f"{ts:,} steps"]
        hist = self._tb.setdefault("rate_hist", collections.deque())   # (time, steps) over the last minute
        now = time.time()
        if not paused and ts > 0:
            hist.append((now, ts))
        while hist and now - hist[0][0] > 60.0:
            hist.popleft()
        rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0]) if len(hist) > 1 and \
            hist[-1][0] - hist[0][0] > 3.0 else 0.0
        if rate > 1:
            parts.append(f"{rate:,.0f} steps/s")
            if total:
                rem = max(0.0, (total - ts) / rate)
                if rem >= 3600:
                    parts.append(f"about {int(rem // 3600)} h {int(round(rem % 3600 / 300.0) * 5):02d} min left")
                elif rem >= 120:
                    parts.append(f"about {int(round(rem / 60.0))} min left")
                else:
                    parts.append("less than 2 min left")
        elif not paused:
            parts.append("measuring speed…")
        el = time.time() - self._tb["t0"]
        parts.append(f"running {int(el // 3600)}:{int(el % 3600 // 60):02d}:{int(el % 60):02d}")
        self.tb_numbers.setText("    ".join(parts))
        self._set_title_progress(frac)

    def _banner_detail(self):
        bits = [self._tb.get("what", "")]
        if self._tb["episodes"]:
            bits.append(f"{self._tb['episodes']:,} episodes")
        if getattr(self, "_difficulty", None) is not None:
            bits.append(f"difficulty {self._difficulty:.2f}")
        if self._tb.get("eval"):
            bits.append(self._tb["eval"])
        self.tb_detail.setText("    ".join(b for b in bits if b))

    def _banner_finished(self, title: str = "Training finished", note: Optional[str] = None):
        if not self._tb.get("t0"):
            return
        self.set_training_highlight(False)
        el = time.time() - self._tb["t0"]
        self._tb["t0"] = None
        self.tb_bar.setRange(0, 1000)
        self.tb_state.setText(title)
        self.tb_numbers.setText(note or (f"after {int(el // 60)} min {int(el % 60):02d} s. The best policy is in the "
                                         "workspace (Interactive policy → Best policy shows it in the 3D view)."))
        for w_ in (self.tb_pause, self.tb_stop):
            w_.setVisible(False)
        self.tb_close.setVisible(True)
        self._set_title_progress(None)

    def toggle_console(self, *_):
        """Banner button: switch to the training console and back to the previous view."""
        if self.cfg.viewer.mode != "console":
            self._mode_before_console = self.cfg.viewer.mode
            self.set_mode("console")
        else:
            self.set_mode(getattr(self, "_mode_before_console", None) or "single")

    def _banner_pause_resume(self):
        if self._tb.get("paused"):
            self.resume_training()
        else:
            self.pause_training()

    def _set_title_progress(self, frac: Optional[float]):
        self._title_frac = frac
        self._update_title()

    def _build_viewport_bar(self) -> QtWidgets.QWidget:
        """Compact quick-access bar above the 3D viewport: camera presets, overlay pills, status badges."""
        bar = QtWidgets.QFrame()
        bar.setObjectName("card")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(6)
        lay.addWidget(QtWidgets.QLabel("View"))
        self.cam_combo = QtWidgets.QComboBox()
        self.cam_combo.addItems(list(CAMERA_PRESETS.keys()))
        self.cam_combo.setToolTip("Switch 3D camera angle (Alt+1..6)")
        self.cam_combo.activated.connect(lambda i: apply_camera_preset(self.viewport, self.cam_combo.itemText(i)))
        lay.addWidget(self.cam_combo)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        lay.addWidget(sep)

        self.overlay_pills: Dict[str, QtWidgets.QPushButton] = {}
        for key, lbl, tip in (
            ("cog", "CoG", "Show Head CoM, vertical ball axis & offset vector"),
            ("trail", "Trail", "Show ball path trail"),
            ("push", "Push", "Show push / wind force arrows"),
            ("velocity", "Vel", "Show ball velocity arrow"),
            ("contacts", "Contacts", "Show contact points & forces"),
        ):
            b = QtWidgets.QPushButton(lbl)
            b.setObjectName("pill")
            b.setCheckable(True)
            b.setChecked(self.overlays.flags.get(key, False))
            b.setToolTip(tip)
            b.toggled.connect(lambda on, k=key: self._set_overlay(k, on))
            self.overlay_pills[key] = b
            lay.addWidget(b)

        lay.addStretch(1)
        self.lbl_com_badge = QtWidgets.QLabel("CoM: centered")
        self.lbl_com_badge.setObjectName("badge")
        self.lbl_com_badge.setToolTip("Nominal head unit centre-of-mass offset from ball vertical axis")
        lay.addWidget(self.lbl_com_badge)

        self.lbl_policy_badge = QtWidgets.QLabel("Policy: classical")
        self.lbl_policy_badge.setObjectName("badgeOk")
        self.lbl_policy_badge.setToolTip("Active controller driving the 3D viewport")
        lay.addWidget(self.lbl_policy_badge)
        for bd in (self.lbl_com_badge, self.lbl_policy_badge):   # full text when there is room; may be cut on a
            bd.setMinimumWidth(60)                                 # narrow window instead of widening it
        self.update_viewport_badges()
        return bar

    def has_trained_model(self) -> bool:
        return os.path.isfile(os.path.join(task_workspace(self.cfg), "best_policy.onnx"))

    def refresh_model_state(self) -> None:
        """Exports that need a trained model are only enabled once training has saved one."""
        ok = self.has_trained_model()
        tip = "" if ok else "Train a model first (Training tab → Start training). Nothing has been trained yet."
        alive = []
        for w_ in getattr(self, "_model_exports", []):
            if not _alive(w_):
                continue
            alive.append(w_)
            w_.setEnabled(ok)
            w_.setToolTip(tip) if hasattr(w_, "setToolTip") else None
        self._model_exports = alive
        i = self.policy_combo.findData("best") if hasattr(self, "policy_combo") else -1
        if i >= 0:
            item = self.policy_combo.model().item(i)
            if item is not None:
                item.setEnabled(ok)
                item.setToolTip(tip)

    def update_viewport_badges(self) -> None:
        rc = self.cfg.robot
        if hasattr(self, "lbl_com_badge"):
            r_mm = rc.head_cog_offset_radius_m * 1000.0
            if r_mm > 0.05:
                self.lbl_com_badge.setText(
                    f"Head CoM: ({rc.head_cog_offset_x_m*1000:+.0f}, {rc.head_cog_offset_y_m*1000:+.0f}) mm"
                )
            else:
                self.lbl_com_badge.setText("Head CoM: centered")
        if hasattr(self, "lbl_policy_badge"):
            src = getattr(self, "policy_source", "classical")
            names = {"classical": "classical controller (not trained)", "best": "trained model",
                     "bc": "warm-start copy", "file": "loaded .onnx", "zero": "nothing", "initial": "untrained network"}
            self.lbl_policy_badge.setText("Driving: " + names.get(src, src.replace("plugin:", "plugin ")))

    def _build_timeline(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(4, 2, 4, 2)
        self.tl_play = QtWidgets.QPushButton("▶")
        self.tl_play.setFixedWidth(36)
        self.tl_play.clicked.connect(self.toggle_sim)
        lay.addWidget(self.tl_play)
        lay.addWidget(QtWidgets.QLabel("Timeline"))
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(self._scrub_begin)
        self.slider.valueChanged.connect(self._scrub)
        lay.addWidget(self.slider, 1)
        self.tl_label = QtWidgets.QLabel("t = 0.00 s")
        self.tl_label.setMinimumWidth(170)
        lay.addWidget(self.tl_label)
        live = QtWidgets.QPushButton("● Live")
        live.clicked.connect(self._go_live)
        lay.addWidget(live)
        lay.addWidget(QtWidgets.QLabel("Speed"))
        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItems(["0.25x", "0.5x", "1x", "2x", "4x"])
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.currentTextChanged.connect(lambda s: setattr(self, "speed", float(s[:-1])))
        lay.addWidget(self.speed_combo)
        return w

    # ---------------------------------------------------- configuration tabs
    def _build_config_tabs(self):
        container = QtWidgets.QWidget()
        clay = QtWidgets.QVBoxLayout(container)
        clay.setContentsMargins(4, 4, 4, 4)
        clay.setSpacing(4)

        sbar = QtWidgets.QHBoxLayout()
        self.cfg_search = QtWidgets.QLineEdit()
        self.cfg_search.setPlaceholderText("Find a setting in any tab (e.g. CoM, slope, latency, torque)")
        self.cfg_search.setClearButtonEnabled(True)
        self.cfg_search.textChanged.connect(self._filter_config_params)
        sbar.addWidget(self.cfg_search, 1)
        self.cfg_search_lbl = QtWidgets.QLabel("")
        self.cfg_search_lbl.setObjectName("muted")
        sbar.addWidget(self.cfg_search_lbl)
        clay.addLayout(sbar)

        self.cfg_tabs = QtWidgets.QTabWidget()
        self.cfg_tabs.addTab(self._resettable(self._tab_robot(), ["robot"]), "Robot")
        self.cfg_tabs.addTab(self._resettable(self._tab_randomization(), ["randomization"]), "Randomization")
        self.cfg_tabs.addTab(self._resettable(self._tab_terrain(), ["terrain", "disturbance"]), "Terrain")
        self.cfg_tabs.addTab(self._resettable(self._tab_episode(), ["episode"]), "Episode")
        self.cfg_tabs.addTab(self._resettable(self._tab_training(), ["network", "training"]), "Training")
        self.bench_panel = BenchPanel(self)
        self._bench_tab = self._resettable(self.bench_panel, ["bench"])
        self.cfg_tabs.addTab(self._bench_tab, "Bench")
        self.cfg_tabs.addTab(self._tab_inspector(), "Inspector")
        for i, tip in enumerate(("Robot geometry, head and motors", "Domain randomisation of every physical value",
                                 "Terrain, slopes and external pushes", "Episode control, waypoint target and rewards",
                                 "Network, training, curriculum, parameter uncertainty and exports",
                                 "Stepper bench: one motor + encoder, tests and motor-control training",
                                 "Select parts, edit properties and the model XML")):
            self.cfg_tabs.setTabToolTip(i, tip)
        clay.addWidget(self.cfg_tabs, 1)
        self.help_panel = QtWidgets.QLabel(HELP_DEFAULT)
        self.help_panel.setObjectName("helpPanel")
        self.help_panel.setWordWrap(True)
        self.help_panel.setTextFormat(Qt.RichText)
        self.help_panel.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.help_panel.setMinimumHeight(70)
        self.help_panel.setMaximumHeight(110)
        clay.addWidget(self.help_panel)
        if not getattr(self, "_help_filter", False):          # one app-wide filter, also after UI rebuilds
            QtWidgets.QApplication.instance().installEventFilter(self)
            self._help_filter = True
        self.left_dock.setWidget(container)

    def _filter_config_params(self, text: str) -> None:
        q = text.strip().lower()
        if not q:
            for i in range(self.cfg_tabs.count()):
                for gb in self.cfg_tabs.widget(i).findChildren(QtWidgets.QGroupBox):
                    gb.setVisible(True)
            self.cfg_search_lbl.setText("")
            return
        first_tab, matches = None, 0
        for i in range(self.cfg_tabs.count()):
            tab_w = self.cfg_tabs.widget(i)
            tab_hit = False
            for gb in tab_w.findChildren(QtWidgets.QGroupBox):
                hay = gb.title().lower() + " " + " ".join(
                    lbl.text().lower() for lbl in gb.findChildren(QtWidgets.QLabel)
                ) + " " + " ".join(
                    cb.text().lower() for cb in gb.findChildren(QtWidgets.QCheckBox)
                )
                hit = q in hay
                gb.setVisible(hit)
                if hit:
                    tab_hit = True
                    matches += 1
            if tab_hit and first_tab is None:
                first_tab = i
        if first_tab is not None:
            self.cfg_tabs.setCurrentIndex(first_tab)
        self.cfg_search_lbl.setText(f"{matches} group{'s' if matches != 1 else ''}")

    def _resettable(self, widget: QtWidgets.QWidget, sections: List[str]) -> QtWidgets.QWidget:
        """Wrap a config tab with a 'reset this tab' bar."""
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.addStretch(1)
        b = QtWidgets.QPushButton("Reset this tab")
        b.setToolTip("Restore factory defaults for: " + ", ".join(sections))
        b.clicked.connect(lambda: self.reset_sections(sections))
        bar.addWidget(b)
        lay.addLayout(bar)
        lay.addWidget(scroll(widget), 1)
        return w

    def eventFilter(self, obj, ev):
        """Config-dock help: the description of the field under the mouse / with focus, with its name."""
        if ev.type() in (QtCore.QEvent.Enter, QtCore.QEvent.FocusIn) and isinstance(obj, QtWidgets.QWidget) \
                and getattr(self, "help_panel", None) is not None and obj is not self.help_panel:
            try:
                if self.left_dock.isAncestorOf(obj):
                    self._show_field_help(obj)
            except RuntimeError:          # widget deleted during a UI rebuild
                pass
        return False

    def _show_field_help(self, w: QtWidgets.QWidget) -> None:
        tip, name, cur = "", "", w
        for _ in range(4):                       # the field itself, or its spinbox / distribution row
            if cur is None or cur is self.left_dock:
                break
            tip = tip or cur.toolTip()
            lay = cur.parentWidget().layout() if cur.parentWidget() else None
            if not name and isinstance(lay, QtWidgets.QFormLayout):
                lbl = lay.labelForField(cur)
                name = lbl.text() if isinstance(lbl, QtWidgets.QLabel) else ""
            if tip and (name or isinstance(cur, (QtWidgets.QAbstractButton, QtWidgets.QGroupBox))):
                break
            cur = cur.parentWidget()
        if not tip:
            return
        import html as _html
        if not name and isinstance(w, QtWidgets.QAbstractButton):
            name = w.text().replace("&&", "&")
        head = f"<b>{_html.escape(name)}</b><br>" if name else ""
        self.help_panel.setText(head + _html.escape(tip).replace("\n", "<br>"))

    def reset_sections(self, sections: List[str]):
        d = default_config()
        for sec in sections:
            setattr(self.cfg, sec, getattr(d, sec))
        self._rebuild_config_ui()
        self.rebuild_sim()
        self.log(f"Reset to defaults: {', '.join(sections)}")

    @staticmethod
    def _mark(widget: QtWidgets.QWidget, ok: bool, msg: str = "") -> None:
        widget.setStyleSheet("" if ok else "border: 2px solid #e5484d;")
        widget.setToolTip(widget.toolTip().split("\n⚠")[0] + ("" if ok else f"\n⚠ {msg}"))

    def _bind(self, obj, attr, widget, kind="reset"):
        """Bind a widget's value to a config attribute. kind: live | reset | rebuild."""
        scale = widget.property("si_scale")

        def setter(v):
            setattr(obj, attr, v * scale if scale else v)
            self.config_changed(kind)
        tip = tooltip_for(obj, attr)
        if tip:
            widget.setToolTip(tip)
        if isinstance(widget, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
            widget.valueChanged.connect(setter)
        elif isinstance(widget, QtWidgets.QCheckBox):
            widget.toggled.connect(setter)
        elif isinstance(widget, QtWidgets.QComboBox):
            widget.currentTextChanged.connect(lambda t: setter(widget.currentData() or t))
        return widget

    def _dp_row(self, form, label, dp, kind="reset", decimals=4):
        help_text = ROW_TOOLTIPS.get(label, "")
        w = DistributionWidget(dp, decimals, help_text=help_text)
        w.changed.connect(lambda: self.config_changed(kind))
        lbl = QtWidgets.QLabel(label)
        lbl.setToolTip(help_text)
        form.addRow(lbl, w)
        return w

    def _robustness_schedule_group(self) -> QtWidgets.QGroupBox:
        """Robustness manager: switch the randomisation groups on one after another, each with its own window
        and strength, instead of everything at once."""
        rs = self.cfg.robustness
        g = QtWidgets.QGroupBox("Robustness schedule (when each randomisation switches on)")
        g.setProperty("trainingRole", True)
        v = QtWidgets.QVBoxLayout(g)
        note = QtWidgets.QLabel("During training the difficulty climbs from 0 to 1. Each group below starts at "
                                "<b>Start</b>, reaches <b>Strength</b> of its range at <b>Full</b>. Needs the "
                                "automatic curriculum (Training tab); without it everything is at full strength "
                                "from the first step.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        v.addWidget(note)
        top = QtWidgets.QHBoxLayout()
        stag = QtWidgets.QCheckBox("One after another")
        stag.setChecked(rs.staggered)
        stag.setToolTip("Off = every randomisation follows the difficulty together (all at once)")
        self._bind(rs, "staggered", stag, "live")
        top.addWidget(stag)
        by = QtWidgets.QComboBox()
        by.addItem("as the robot succeeds (curriculum)", "curriculum")
        by.addItem("over the training steps", "progress")
        by.setCurrentIndex(max(0, by.findData(rs.ramp_by)))
        by.setToolTip("Curriculum: the difficulty rises when the robot survives long enough.\n"
                      "Training steps: the difficulty follows the share of steps done (5 % increments).")
        self._bind(rs, "ramp_by", by, "live")
        top.addWidget(QtWidgets.QLabel("Ramp"))
        top.addWidget(by, 1)
        v.addLayout(top)
        grid = QtWidgets.QGridLayout()
        for c, h in enumerate(("Group", "Start", "Full", "Strength")):
            lb = QtWidgets.QLabel(f"<b>{h}</b>")
            grid.addWidget(lb, 0, c)
        self._ramp_spins = {}
        for r_, (key, label) in enumerate(RAMP_GROUPS, start=1):
            gr = getattr(rs, key)
            lb = QtWidgets.QLabel(label.split(":")[0].split(" ")[0])
            lb.setToolTip(label)
            grid.addWidget(lb, r_, 0)
            for c, attr in enumerate(("start", "full", "strength"), start=1):
                sp = ispin(int(round(getattr(gr, attr) * 100)), 0, 100, 5, "%")
                sp.setProperty("si_scale", 0.01)
                sp.setMinimumWidth(64)
                sp.setToolTip({"start": "Difficulty at which this group starts to randomise",
                               "full": "Difficulty at which it reaches its strength",
                               "strength": "Share of the configured range used at full (robustness %)"}[attr])
                self._bind(gr, attr, sp, "live")
                sp.valueChanged.connect(lambda _v: self._update_ramp_preview())
                grid.addWidget(sp, r_, c)
                self._ramp_spins[(key, attr)] = sp
        grid.setColumnStretch(0, 1)
        v.addLayout(grid)
        stag.toggled.connect(lambda _on: self._update_ramp_preview())
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("All at once", lambda: self._ramp_preset(False)),
                        ("One after another (default)", lambda: self._ramp_preset(True))):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        self.ramp_preview = pg.PlotWidget()
        self.ramp_preview.setFixedHeight(150)
        self.ramp_preview.setMouseEnabled(False, False)
        self.ramp_preview.setLabel("bottom", "difficulty")
        self.ramp_preview.setYRange(0, 105, padding=0)
        self.ramp_preview.hideButtons()
        v.addWidget(self.ramp_preview)
        self._update_ramp_preview()
        return g

    def _ramp_preset(self, staggered: bool) -> None:
        d = RobustnessSchedule()
        d.staggered = staggered
        d.ramp_by = self.cfg.robustness.ramp_by
        self.cfg.robustness = d
        self._rebuild_config_ui()
        self.config_changed("live")

    def _update_ramp_preview(self) -> None:
        p = getattr(self, "ramp_preview", None)
        if p is None or not _alive(p):
            return
        p.clear()
        xs = np.linspace(0, 1, 101)
        names = []
        for i, (key, label) in enumerate(RAMP_GROUPS):
            col = PLOT_PENS[i % len(PLOT_PENS)]
            ys = [100.0 * group_level(self.cfg.robustness, key, x) for x in xs]
            p.plot(xs, ys, pen=pg.mkPen(col, width=2))
            names.append(f"<span style='color:{col}'>──</span>&nbsp;{label.split(':')[0].split(' ')[0]}")
        p.setTitle("<span style='font-size:7.5pt'>" + "&nbsp;&nbsp;".join(names) + "</span>")

    def _tab_robot(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        rc = self.cfg.robot
        g = QtWidgets.QGroupBox("Omniwheel contact geometry")
        f = QtWidgets.QFormLayout(g)
        zl = QtWidgets.QHBoxLayout()
        self.zenith_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.zenith_slider.setRange(150, 600)
        self.zenith_slider.setValue(int(round(rc.zenith_angle_deg * 10)))
        self.zenith_lbl = QtWidgets.QLabel(f"{rc.zenith_angle_deg:.1f}°")
        self.zenith_lbl.setMinimumWidth(48)

        def zen(val):
            rc.zenith_angle_deg = val / 10.0
            self.zenith_lbl.setText(f"{rc.zenith_angle_deg:.1f}°")
            self.config_changed("rebuild")
        self.zenith_slider.valueChanged.connect(zen)
        zl.addWidget(self.zenith_slider)
        zl.addWidget(self.zenith_lbl)
        f.addRow("Zenith (contact) angle", zl)
        az = QtWidgets.QLineEdit(", ".join(f"{a:g}" for a in rc.wheel_azimuths_deg))

        def set_az():
            try:
                vals = [float(x) for x in az.text().replace(";", ",").split(",") if x.strip()]
                ok = len(vals) == 3
            except ValueError:
                ok = False
            self._mark(az, ok, "Exactly three angles in degrees, e.g. 0, 120, 240")
            if ok:
                rc.wheel_azimuths_deg = vals
                self.config_changed("rebuild")
            else:
                self.statusBar().showMessage("Wheel azimuths need exactly 3 numbers", 5000)
        az.editingFinished.connect(set_az)
        f.addRow("Wheel azimuths [deg]", az)
        f.addRow("Wheel diameter", self._bind(rc, "wheel_diameter_m", mmspin(rc.wheel_diameter_m, 0.02, 0.2, 0.001), "rebuild"))
        f.addRow("Wheel width", self._bind(rc, "wheel_width_m", mmspin(rc.wheel_width_m, 0.005, 0.08, 0.001), "rebuild"))
        f.addRow("Rollers per row", self._bind(rc, "rollers_per_row", ispin(rc.rollers_per_row, 3, 16), "rebuild"))
        om = QtWidgets.QComboBox()
        om.addItem("Virtual (Jacobian, fast RL)", "virtual")
        om.addItem("Multi-roller contact (high fidelity)", "roller")
        om.setCurrentIndex(0 if rc.omniwheel_model == "virtual" else 1)
        f.addRow("Omniwheel model", self._bind(rc, "omniwheel_model", om, "rebuild"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Ball && head (nominal)")
        f = QtWidgets.QFormLayout(g)
        f.addRow("Ball radius", self._bind(rc, "ball_radius_m", mmspin(rc.ball_radius_m, 0.05, 0.5, 0.005), "rebuild"))
        f.addRow("Ball inertia factor k (I=kmR²)", self._bind(rc, "ball_inertia_factor", fspin(rc.ball_inertia_factor, 0.3, 0.7, 0.01, 3), "rebuild"))
        f.addRow("Ball mesh subdivisions", self._bind(rc, "ball_mesh_subdivisions", ispin(rc.ball_mesh_subdivisions, 1, 5), "rebuild"))
        f.addRow("Head mass (geometry)", self._bind(rc, "head_mass_kg", fspin(rc.head_mass_kg, 0.2, 20, 0.05, 3, "kg"), "rebuild"))
        f.addRow("Head CoG above ball top", self._bind(rc, "head_cog_height_m", mmspin(rc.head_cog_height_m, 0.0, 0.5, 0.005), "rebuild"))
        self.head_com_eq_lbl = QtWidgets.QLabel()
        self.head_com_eq_lbl.setObjectName("muted")
        self.head_com_eq_lbl.setWordWrap(True)

        def _refresh_com_eq():
            peq, req = rc.head_cog_equilibrium_tilt_rad()
            r_mm = rc.head_cog_offset_radius_m * 1000.0
            self.head_com_eq_lbl.setText(
                f"Offset |d| = {r_mm:.1f} mm → balance lean: pitch {math.degrees(peq):+.2f}°, roll {math.degrees(req):+.2f}°"
            )
            self.update_viewport_badges()

        sp_cx = self._bind(rc, "head_cog_offset_x_m", mmspin(rc.head_cog_offset_x_m, -0.08, 0.08, 0.002), "rebuild")
        sp_cy = self._bind(rc, "head_cog_offset_y_m", mmspin(rc.head_cog_offset_y_m, -0.08, 0.08, 0.002), "rebuild")
        sp_cx.valueChanged.connect(lambda _v: _refresh_com_eq())
        sp_cy.valueChanged.connect(lambda _v: _refresh_com_eq())
        f.addRow("Head CoM offset X (+front)", sp_cx)
        f.addRow("Head CoM offset Y (+left)", sp_cy)
        _refresh_com_eq()
        f.addRow("CoM equilibrium", self.head_com_eq_lbl)
        f.addRow("Head radius (½ width)", self._bind(rc, "head_radius_m", mmspin(rc.head_radius_m, 0.05, 0.4, 0.005), "rebuild"))
        for attr, label in (("head_dome_height_m", "Head dome height"), ("head_collar_height_m", "Head lower part height")):
            sp_ = mmspin(getattr(rc, attr), 0.0, 0.5, 0.005)
            sp_.setSpecialValueText("auto")
            f.addRow(label, self._bind(rc, attr, sp_, "rebuild"))
        f.addRow("Extra gap above ball", self._bind(rc, "head_clearance_m", mmspin(rc.head_clearance_m, 0.0, 0.1, 0.002), "rebuild"))
        irow = QtWidgets.QHBoxLayout()
        for i, lbl in enumerate(("Ixx", "Iyy", "Izz")):
            sp_ = fspin(rc.head_inertia_kgm2[i], 0.0, 2.0, 0.001, 5)
            sp_.setSpecialValueText(f"{lbl} auto")
            sp_.setMinimumWidth(60)
            sp_.setToolTip("Head inertia about its CoM. All three 'auto' = estimated from mass and size; enter "
                           "measured values (bifilar pendulum) for an accurate model.")

            def _set_I(v, i=i):
                rc.head_inertia_kgm2[i] = float(v)
                self.config_changed("rebuild")
            sp_.valueChanged.connect(_set_I)
            irow.addWidget(sp_)
        f.addRow("Head inertia [kg·m²]", irow)
        f.addRow("IMU height above ball top", self._bind(rc, "imu_height_m", mmspin(rc.imu_height_m, 0, 0.4, 0.005), "rebuild"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("JK42HS40-1704-83AF + TMC2208")
        f = QtWidgets.QFormLayout(g)
        f.addRow("Holding torque", self._bind(rc, "stepper_holding_torque_nm", fspin(rc.stepper_holding_torque_nm, 0.05, 3, 0.01, 3, "N·m"), "rebuild"))
        f.addRow("Microsteps", self._bind(rc, "tmc2208_microsteps", ispin(rc.tmc2208_microsteps, 1, 256), "reset"))
        f.addRow("Servo stiffness kv", self._bind(rc, "stepper_kv", fspin(rc.stepper_kv, 0.01, 10, 0.05, 3, "N·m·s"), "rebuild"))
        f.addRow("Corner speed", self._bind(rc, "stepper_corner_speed_rads", fspin(rc.stepper_corner_speed_rads, 1, 200, 1, 1, "rad/s"), "reset"))
        f.addRow("Max speed", self._bind(rc, "stepper_max_speed_rads", fspin(rc.stepper_max_speed_rads, 1, 300, 1, 1, "rad/s"), "rebuild"))
        f.addRow("Torque left at max speed", self._bind(rc, "stepper_torque_at_max_frac", fspin(rc.stepper_torque_at_max_frac, 0.05, 1, 0.05, 2), "reset"))
        f.addRow("Physics timestep", self._bind(rc, "physics_timestep_s", fspin(rc.physics_timestep_s, 0.0002, 0.01, 0.0005, 4, "s"), "rebuild"))
        f.addRow("Control rate", self._bind(rc, "control_hz", fspin(rc.control_hz, 10, 1000, 10, 0, "Hz"), "rebuild"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Validation rig")
        f = QtWidgets.QFormLayout(g)
        self.rig_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.rig_slider.setRange(-450, 450)
        self.rig_lbl = QtWidgets.QLabel("0.0 rad/s")

        def rig(vv):
            self.rig_cmd = vv / 10.0
            self.rig_lbl.setText(f"{self.rig_cmd:.1f} rad/s")
        self.rig_slider.valueChanged.connect(rig)
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.rig_slider)
        hl.addWidget(self.rig_lbl)
        f.addRow("Motor command", hl)
        self.rig_info = QtWidgets.QLabel("Select 'Validation Rig' in the model switcher.")
        self.rig_info.setWordWrap(True)
        self.rig_info.setObjectName("muted")
        f.addRow(self.rig_info)
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tab_randomization(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        r = self.cfg.randomization
        note = QtWidgets.QLabel("Every parameter is re-sampled on every reset (manual or after a fall). "
                                "Constant / Uniform(min,max) / Normal(μ,σ) with safety clamping.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        v.addWidget(note)
        grp_presets = QtWidgets.QGroupBox("Quick robustness presets")
        pl = QtWidgets.QHBoxLayout(grp_presets)
        for key, lbl in (("ideal", "Ideal"), ("mild", "Mild"), ("real_world", "Real-World ★"), ("aggressive", "Aggressive")):
            b = QtWidgets.QPushButton(lbl)
            b.clicked.connect(lambda _=False, k=key: self.apply_robustness_tier(k))
            pl.addWidget(b)
        v.addWidget(grp_presets)
        v.addWidget(self._robustness_schedule_group())
        g = QtWidgets.QGroupBox("Ball")
        f = QtWidgets.QFormLayout(g)
        self._dp_row(f, "Mass", r.ball.mass_kg)
        self._dp_row(f, "Sliding grip μ", r.ball.sliding_grip)
        self._dp_row(f, "Torsional friction", r.ball.torsional_friction, decimals=5)
        self._dp_row(f, "Rolling resistance", r.ball.rolling_resistance, decimals=5)
        self._dp_row(f, "Non-sphericity", r.ball.non_sphericity)
        self._dp_row(f, "Dent / bump depth", r.ball.dent_depth_m, decimals=5)
        f.addRow("Dent count", self._bind(r.ball, "dent_count", ispin(r.ball.dent_count, 0, 200), "reset"))
        self._dp_row(f, "CoM offset |d|", r.ball.com_offset_m, decimals=5)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Omniwheels (asymmetric wear)")
        f = QtWidgets.QFormLayout(g)
        self._dp_row(f, "Longitudinal grip μ", r.wheels.longitudinal_grip)
        self._dp_row(f, "Lateral roller resistance", r.wheels.lateral_roller_resistance, decimals=5)
        self._dp_row(f, "Rolling resistance", r.wheels.rolling_resistance, decimals=5)
        for i in range(3):
            self._dp_row(f, f"Wheel {i + 1} diameter offset", r.wheels.diameter_offset_frac[i])
            self._dp_row(f, f"Wheel {i + 1} grip offset", r.wheels.grip_offset_frac[i])
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Head")
        f = QtWidgets.QFormLayout(g)
        self._dp_row(f, "Total head mass", r.head.mass_kg)
        self._dp_row(f, "CoG offset dx", r.head.cog_dx_m)
        self._dp_row(f, "CoG offset dy", r.head.cog_dy_m)
        self._dp_row(f, "CoG offset dz", r.head.cog_dz_m)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Actuator imperfections")
        f = QtWidgets.QFormLayout(g)
        self._dp_row(f, "Voltage sag torque scale", r.actuators.voltage_torque_scale)
        self._dp_row(f, "Stepper deadband", r.actuators.deadband_rads)
        self._dp_row(f, "Command latency", r.actuators.latency_steps)
        self._dp_row(f, "Servo stiffness scale", r.actuators.kv_scale)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("IMU (Nano 33 IoT LSM6DS3) && encoders")
        f = QtWidgets.QFormLayout(g)
        for k, lbl in (("orient_noise_std_rad", "Roll/pitch/yaw noise σ"), ("orient_drift_std_rad", "Roll/pitch drift"),
                       ("yaw_drift_std_rad", "Yaw drift (no magnetometer)"), ("gyro_noise_std_rads", "Gyro noise σ"),
                       ("gyro_drift_std_rads", "Gyro bias random walk"), ("accel_noise_std_ms2", "Accel noise σ"),
                       ("accel_drift_std_ms2", "Accel bias random walk"), ("encoder_noise_std_rads", "Encoder vel noise σ")):
            self._dp_row(f, lbl, getattr(r.imu, k), decimals=5)
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tab_terrain(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        t = self.cfg.terrain
        g = QtWidgets.QGroupBox("Map && domain-randomisation layers")
        f = QtWidgets.QFormLayout(g)
        mp = QtWidgets.QComboBox()
        mp.addItem("Standard Flat Ground", "flat")
        mp.addItem("Obstacle Arena", "obstacle_arena")
        mp.setCurrentIndex(0 if t.map_name == "flat" else 1)
        f.addRow("Map", self._bind(t, "map_name", mp, "rebuild"))
        for attr, lbl in (("off_ideal_nominal", "Off (Ideal Nominal Physics)"),
                          ("variable_grip", "Variable Ground Texture / Grip"),
                          ("rough_heightfield", "Procedural Rough Ground (Heightfield)"),
                          ("walls", "Walls / Arena Boundaries"), ("ramps", "Minor Ramps && Slopes"),
                          ("bumps_stairs", "Speed Bumps && Stairs")):
            cb = QtWidgets.QCheckBox(lbl)
            cb.setChecked(getattr(t, attr))
            f.addRow(self._bind(t, attr, cb, "reset" if attr == "off_ideal_nominal" else "rebuild"))
        f.addRow("Arena half-size", self._bind(t, "arena_half_size_m", fspin(t.arena_half_size_m, 1, 20, 0.5, 1, "m"), "rebuild"))
        self._dp_row(f, "Ground slope / flatness", t.ground_tilt_deg, decimals=2)
        self._dp_row(f, "Ground grip factor", t.tile_grip_factor)
        f.addRow("Rough amplitude", self._bind(t, "rough_amplitude_m", mmspin(t.rough_amplitude_m, 0.001, 0.1, 0.002), "rebuild"))
        f.addRow("Ramp slope", self._bind(t, "ramp_slope_deg", fspin(t.ramp_slope_deg, 1, 25, 0.5, 1, "deg"), "rebuild"))
        f.addRow("Bump height", self._bind(t, "bump_height_m", mmspin(t.bump_height_m, 0.002, 0.08, 0.002), "rebuild"))
        f.addRow("Stair step", self._bind(t, "stair_step_m", mmspin(t.stair_step_m, 0.002, 0.08, 0.002), "rebuild"))
        f.addRow("Layout seed", self._bind(t, "layout_seed", ispin(t.layout_seed, 0, 99999), "rebuild"))
        v.addWidget(g)
        d = self.cfg.disturbance
        g = QtWidgets.QGroupBox("Intermittent external pushes (xfrc_applied)")
        f = QtWidgets.QFormLayout(g)
        cb = QtWidgets.QCheckBox("Enable automatic pushes")
        cb.setChecked(d.enabled)
        f.addRow(self._bind(d, "enabled", cb, "live"))
        tb = QtWidgets.QComboBox()
        tb.addItem("Head", "head")
        tb.addItem("Ball", "ball")
        tb.setCurrentIndex(0 if d.target_body == "head" else 1)
        f.addRow("Apply to", self._bind(d, "target_body", tb, "live"))
        self._dp_row(f, "Interval between pushes", d.interval_s, "live")
        self._dp_row(f, "Force magnitude", d.magnitude_n, "live")
        self._dp_row(f, "Direction azimuth", d.azimuth_deg, "live")
        self._dp_row(f, "Direction elevation", d.elevation_deg, "live")
        self._dp_row(f, "Push duration", d.duration_s, "live")
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tab_episode(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        e = self.cfg.episode
        g = QtWidgets.QGroupBox("Episode control")
        f = QtWidgets.QFormLayout(g)
        cb = QtWidgets.QCheckBox("Auto-reset on fall")
        cb.setChecked(e.auto_reset_on_fall)
        f.addRow(self._bind(e, "auto_reset_on_fall", cb, "live"))
        f.addRow("Fall tilt threshold", self._bind(e, "fall_tilt_deg", fspin(e.fall_tilt_deg, 2, 90, 1, 1, "deg"), "live"))
        cb2 = QtWidgets.QCheckBox("Detect head-ball contact loss")
        cb2.setChecked(e.detect_contact_loss)
        f.addRow(self._bind(e, "detect_contact_loss", cb2, "live"))
        f.addRow("Max episode length", self._bind(e, "max_episode_s", fspin(e.max_episode_s, 1, 3600, 1, 1, "s"), "reset"))
        f.addRow("Spawn X (centre = 0)", self._bind(e, "spawn_x_m", fspin(e.spawn_x_m, -20, 20, 0.1, 3, "m"), "rebuild"))
        f.addRow("Spawn Y (centre = 0)", self._bind(e, "spawn_y_m", fspin(e.spawn_y_m, -20, 20, 0.1, 3, "m"), "rebuild"))
        self._dp_row(f, "Initial tilt", e.init_tilt_deg)
        self._dp_row(f, "Initial yaw", e.init_yaw_deg)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Live waypoint target (Ctrl+click in viewport)")
        f = QtWidgets.QFormLayout(g)
        self.target_cb = QtWidgets.QCheckBox("Enable target endpoint")
        self.target_cb.setChecked(e.target_enabled)
        self.tx = fspin(e.target_x_m.nominal(), -20, 20, 0.05, 3, "m")
        self.ty = fspin(e.target_y_m.nominal(), -20, 20, 0.05, 3, "m")
        self.target_cb.toggled.connect(self._target_changed)
        self.tx.valueChanged.connect(self._target_changed)
        self.ty.valueChanged.connect(self._target_changed)
        f.addRow(self.target_cb)
        f.addRow("Target X", self.tx)
        f.addRow("Target Y", self.ty)
        self._dp_row(f, "Training target X distribution", e.target_x_m)
        self._dp_row(f, "Training target Y distribution", e.target_y_m)
        f.addRow("Reach radius", self._bind(e, "target_reach_radius_m", fspin(e.target_reach_radius_m, 0.01, 2, 0.01, 3, "m"), "live"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Reward weights")
        f = QtWidgets.QFormLayout(g)
        for k in e.reward.__dataclass_fields__:
            f.addRow(k, self._bind(e.reward, k, fspin(getattr(e.reward, k), 0, 1000, 0.01, 3), "live"))
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tab_training(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        n = self.cfg.network
        g = QtWidgets.QGroupBox("Policy network (tanh MLP)")
        g.setProperty("trainingRole", True)
        f = QtWidgets.QFormLayout(g)
        self.hidden_edit = QtWidgets.QLineEdit(", ".join(str(x) for x in n.hidden_layers))
        self.hidden_edit.setToolTip("e.g. 64, 64  or  128, 128, 64")

        def set_hidden():
            try:
                vals = [int(x) for x in self.hidden_edit.text().replace(";", ",").split(",") if x.strip()]
                ok = bool(vals) and all(1 <= x <= 4096 for x in vals)
            except ValueError:
                ok = False
            self._mark(self.hidden_edit, ok, "Enter 1-8 comma-separated layer sizes (1-4096), e.g. 64, 64")
            if not ok:
                self.statusBar().showMessage("Invalid hidden layers - kept the previous value", 5000)
                return
            n.hidden_layers = vals
            self.log(f"Hidden layers -> {vals} (new cold-start ONNX on next training start)")
        self.hidden_edit.editingFinished.connect(set_hidden)
        f.addRow("Hidden layers", self.hidden_edit)
        mem = ispin(n.obs_history, 1, 10, 1, "readings")
        mem.setSpecialValueText("off (current reading only)")
        mem.setToolTip("Memory: the policy also sees the previous readings (newest first). With parameter "
                       "uncertainty every episode is a slightly different robot; from how it responded over the last "
                       "few steps the policy can tell which one. 3-5 is a good start. Exported ONNX / C++ and the "
                       "Jetson runners keep the history themselves.")
        f.addRow("Memory", self._bind(n, "obs_history", mem, "reset"))
        ini = QtWidgets.QComboBox()
        ini.addItem("Orthogonal", "orthogonal")
        ini.addItem("Xavier uniform", "xavier")
        ini.setCurrentIndex(0 if n.init == "orthogonal" else 1)
        f.addRow("Weight init", self._bind(n, "init", ini, "live"))
        am = QtWidgets.QComboBox()
        am.addItem("Stepper target velocity / step-rate", "velocity")
        am.addItem("Motor torque", "torque")
        am.setCurrentIndex(0 if n.action_mode == "velocity" else 1)
        f.addRow("Action type", self._bind(n, "action_mode", am, "rebuild"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Active inputs (observation mask)")
        g.setProperty("trainingRole", True)
        gl = QtWidgets.QVBoxLayout(g)
        for grp in OBS_GROUPS:
            cb = QtWidgets.QCheckBox(f"{grp.label}  ({len(grp.channels)})")
            cb.setChecked(n.obs_mask.get(grp.key, grp.default_on))
            cb.toggled.connect(lambda on, k=grp.key: (n.obs_mask.__setitem__(k, on), self.config_changed("rebuild")))
            gl.addWidget(cb)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Active outputs (action mask)")
        g.setProperty("trainingRole", True)
        gl = QtWidgets.QHBoxLayout(g)
        for i in range(3):
            cb = QtWidgets.QCheckBox(f"Motor {i + 1}")
            cb.setChecked(n.action_mask[i])
            cb.toggled.connect(lambda on, i=i: (n.action_mask.__setitem__(i, on), self.config_changed("rebuild")))
            gl.addWidget(cb)
        v.addWidget(g)
        t = self.cfg.training
        g = QtWidgets.QGroupBox("Training (Stable-Baselines3)")
        g.setProperty("trainingRole", True)
        f = QtWidgets.QFormLayout(g)
        alg = QtWidgets.QComboBox()
        alg.addItems(["PPO", "SAC"])
        alg.setCurrentText(t.algorithm)
        f.addRow("Algorithm", self._bind(t, "algorithm", alg, "live"))
        f.addRow("Parallel envs", self._bind(t, "n_envs", ispin(t.n_envs, 1, 64), "live"))
        ve = QtWidgets.QComboBox()
        ve.addItem("SubprocVecEnv (multi-core)", "subproc")
        ve.addItem("DummyVecEnv (single process)", "dummy")
        ve.setCurrentIndex(0 if t.vec_env == "subproc" else 1)
        f.addRow("Vectorisation", self._bind(t, "vec_env", ve, "live"))
        f.addRow("Total timesteps", self._bind(t, "total_timesteps", ispin(t.total_timesteps, 1000, 2_000_000_000, 100000), "live"))
        f.addRow("Learning rate", self._bind(t, "learning_rate", fspin(t.learning_rate, 1e-6, 1e-1, 1e-4, 6), "live"))
        f.addRow("Rollout steps / env", self._bind(t, "n_steps", ispin(t.n_steps, 16, 65536, 128), "live"))
        f.addRow("Batch size", self._bind(t, "batch_size", ispin(t.batch_size, 16, 65536, 64), "live"))
        f.addRow("γ", self._bind(t, "gamma", fspin(t.gamma, 0.8, 0.9999, 0.001, 4), "live"))
        f.addRow("Auto-save every", self._bind(t, "autosave_every_steps", ispin(t.autosave_every_steps, 1000, 100_000_000, 10000, "steps"), "live"))
        f.addRow("…or every", self._bind(t, "autosave_every_minutes", fspin(t.autosave_every_minutes, 0.5, 600, 0.5, 1, "min"), "live"))
        f.addRow("Seed", self._bind(t, "seed", ispin(t.seed, 0, 2 ** 31 - 1), "live"))
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Warm start && curriculum (recommended)")
        g.setProperty("trainingRole", True)
        f = QtWidgets.QFormLayout(g)
        ws = QtWidgets.QComboBox()
        ws.addItem("Behaviour-clone the classical controller, then RL", "bc_classical")
        ws.addItem("None (RL from scratch)", "none")
        ws.setCurrentIndex(0 if t.warm_start == "bc_classical" else 1)
        f.addRow("Warm start", self._bind(t, "warm_start", ws, "live"))
        f.addRow("Teacher samples", self._bind(t, "bc_samples", ispin(t.bc_samples, 1000, 5_000_000, 10000), "live"))
        cb = QtWidgets.QCheckBox("Automatic curriculum (difficulty 0 → 1)")
        cb.setChecked(t.curriculum)
        f.addRow(self._bind(t, "curriculum", cb, "live"))
        f.addRow("Advance at survival ≥", self._bind(t, "curriculum_threshold", fspin(t.curriculum_threshold, 0.1, 1.0, 0.05, 2), "live"))
        f.addRow("Difficulty step", self._bind(t, "curriculum_step", fspin(t.curriculum_step, 0.05, 1.0, 0.05, 2), "live"))
        worst = QtWidgets.QCheckBox("Best model must also work on shifted robots")
        worst.setChecked(t.select_on_worst)
        worst.setToolTip("While parameter uncertainty is active, every evaluation also runs on robots shifted by it; "
                         "the WORSE of the two scores decides which model is kept as the best.")
        f.addRow(self._bind(t, "select_on_worst", worst, "live"))
        f.addRow("Classical integral", self._bind(t, "classical_integral",
                                                  fspin(t.classical_integral, 0.0, 10.0, 0.5, 1), "reset"))
        v.addWidget(g)
        v.addWidget(self._uncertainty_group())
        g = QtWidgets.QGroupBox("Session")
        g.setProperty("trainingRole", True)
        gl = QtWidgets.QGridLayout(g)
        self.btn_start = QtWidgets.QPushButton("▶ Start training")
        self.btn_start.setObjectName("accent")
        self.btn_stop = QtWidgets.QPushButton("Stop training")
        self.btn_stop.setObjectName("important")
        self.btn_save = QtWidgets.QPushButton("Save session…")
        self.btn_load = QtWidgets.QPushButton("Open session…")
        for i, (b, fn) in enumerate(((self.btn_start, self.start_training), (self.btn_stop, self.stop_training),
                                     (self.btn_save, self.save_session_dialog), (self.btn_load, self.load_session_dialog))):
            b.clicked.connect(fn)
            gl.addWidget(b, i // 2, i % 2)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFormat("%v / %m steps")
        tot = getattr(self, "_train_total", 0)             # survives rebuilding this tab during a run
        if tot:
            self.progress.setRange(0, tot)
            self.progress.setValue(min(getattr(self, "_train_ts", 0), tot))
        gl.addWidget(self.progress, 2, 0, 1, 2)
        self.train_lbl = QtWidgets.QLabel(getattr(self, "_train_lbl_text", "Idle"))
        self.train_lbl.setObjectName("muted")
        gl.addWidget(self.train_lbl, 3, 0, 1, 2)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Interactive policy")
        f = QtWidgets.QFormLayout(g)
        self.policy_combo = QtWidgets.QComboBox()
        self.policy_combo.addItem("Classical controller (built in, not trained)", "classical")
        self.policy_combo.addItem("Trained model (best so far)", "best")
        self.policy_combo.addItem("Warm-start copy of the classical controller", "bc")
        self.policy_combo.addItem("Load .onnx file…", "file")
        self.policy_combo.setToolTip("What drives the robot in the 3D view. This is only for watching: it never "
                                     "trains anything. Training runs separately (Start training above).")
        self.policy_combo.activated.connect(lambda i: self.set_policy(self.policy_combo.itemData(i)))
        f.addRow("Drive viewport with", self.policy_combo)
        v.addWidget(g)
        g = QtWidgets.QGroupBox("Export suite")
        gl = QtWidgets.QGridLayout(g)
        for i, (txt, fn) in enumerate((("Best policy (.onnx)", self.export_best_onnx),
                                       ("C++ policy (.cpp / .h)…", self.export_cpp),
                                       ("Telemetry (.csv)", self.export_csv),
                                       ("Experiment bundle (.zip)", self.export_bundle),
                                       ("Jetson package (.zip)", self.export_jetson_package),
                                       ("Episode video (.mp4)", self.export_video))):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            gl.addWidget(b, i // 2, i % 2)
            if fn in (self.export_best_onnx, self.export_cpp, self.export_bundle):
                self._model_exports = [x for x in getattr(self, "_model_exports", []) if _alive(x)] + [b]
        v.addWidget(g)
        v.addStretch(1)
        QTimer.singleShot(0, self.refresh_model_state)
        self._update_train_buttons()
        return w

    def _tab_inspector(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Body / Geom", "id"])
        self.tree.setColumnWidth(0, 260)
        self.tree.itemSelectionChanged.connect(self._tree_selected)
        v.addWidget(self.tree, 2)
        g = QtWidgets.QGroupBox("Properties (live)")
        self.prop_form = QtWidgets.QFormLayout(g)
        self.prop_edits: Dict[str, QtWidgets.QLineEdit] = {}
        v.addWidget(g)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Apply properties")
        b.setObjectName("important")
        b.clicked.connect(self.apply_properties)
        hb.addWidget(b)
        b = QtWidgets.QPushButton("Clear highlight")
        b.clicked.connect(lambda: self.on_body_selected(-1, -1))
        hb.addWidget(b)
        v.addLayout(hb)
        g = QtWidgets.QGroupBox("XML editor (selected element)")
        gl = QtWidgets.QVBoxLayout(g)
        self.xml_edit = QtWidgets.QPlainTextEdit()
        self.xml_edit.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.xml_edit.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        gl.addWidget(self.xml_edit)
        hb = QtWidgets.QHBoxLayout()
        for txt, fn in (("Apply XML && Recompile", self.apply_xml), ("Edit full model XML", self.show_full_xml),
                        ("Revert to procedural", self.revert_xml)):
            b = QtWidgets.QPushButton(txt)
            if fn == self.apply_xml:
                b.setObjectName("important")
            b.clicked.connect(fn)
            hb.addWidget(b)
        gl.addLayout(hb)
        v.addWidget(g, 3)
        g = QtWidgets.QGroupBox("Custom model RL bindings")
        f = QtWidgets.QFormLayout(g)
        self.bind_imu = QtWidgets.QComboBox()
        self.bind_ball = QtWidgets.QComboBox()
        self.bind_wheels = [QtWidgets.QComboBox() for _ in range(3)]
        f.addRow("IMU body", self.bind_imu)
        f.addRow("Ball body", self.bind_ball)
        for i, cbx in enumerate(self.bind_wheels):
            f.addRow(f"Wheel {i + 1} joint", cbx)
        b = QtWidgets.QPushButton("Bind sensors/actuators && recompile")
        b.setObjectName("important")
        b.clicked.connect(self.apply_bindings)
        f.addRow(b)
        v.addWidget(g)
        return w

    # ---------------------------------------------------------- simulation
    def _uncertainty_group(self) -> QtWidgets.QGroupBox:
        """'Every value +-%' robustness control; changes reach a running training immediately."""
        u = self.cfg.uncertainty
        g = QtWidgets.QGroupBox("Parameter uncertainty (every value ± %)")
        g.setProperty("trainingRole", True)
        f = QtWidgets.QFormLayout(g)
        note = QtWidgets.QLabel("On some episodes every value you set (sizes, masses, CoM, motor data, the centre of "
                                "every randomisation range) is shifted by a random ± percent, so the policy cannot rely "
                                "on exact numbers. Training needs clearly more steps. Can be changed while training "
                                "runs - it applies from the next episodes.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        f.addRow(note)
        self.unc_pct = QtWidgets.QDoubleSpinBox(decimals=1, minimum=0.0, maximum=30.0, singleStep=0.5, suffix=" %")
        self.unc_pct.setValue(u.percent)
        self.unc_pct.setSpecialValueText("off")
        self.unc_frac = QtWidgets.QDoubleSpinBox(decimals=0, minimum=0.0, maximum=100.0, singleStep=5.0,
                                                 suffix=" % of episodes")
        self.unc_frac.setValue(u.episode_fraction * 100.0)
        self.unc_start = QtWidgets.QSpinBox(minimum=0, maximum=2_000_000_000, singleStep=100_000, suffix=" steps")
        self.unc_start.setValue(u.start_after_steps)
        self.unc_start.setToolTip("Let the policy learn the basics first; uncertainty switches on at this step count")
        self.unc_geom = QtWidgets.QCheckBox("Also sizes and angles (rebuilds the model)")
        self.unc_geom.setChecked(u.include_geometry)
        for w_ in (self.unc_pct, self.unc_frac, self.unc_start):
            w_.setKeyboardTracking(False)
            w_.valueChanged.connect(lambda *_: self.set_uncertainty_from_ui())
        self.unc_geom.toggled.connect(lambda *_: self.set_uncertainty_from_ui())
        f.addRow("Uncertainty", self.unc_pct)
        f.addRow("Applied to", self.unc_frac)
        f.addRow("Start after", self.unc_start)
        f.addRow(self.unc_geom)
        auto = QtWidgets.QCheckBox("Raise it automatically while the robot copes")
        auto.setChecked(u.auto)
        auto.setToolTip(f"After each evaluation: +{u.auto_step:g} % when the robot survives "
                        f"{u.auto_up_at * 100:.0f} % of the episode, -{u.auto_step:g} % below "
                        f"{u.auto_down_below * 100:.0f} %, never above the maximum below.")
        f.addRow(self._bind(u, "auto", auto, "live"))
        f.addRow("Automatic maximum", self._bind(u, "auto_max", fspin(u.auto_max, 1.0, 30.0, 1.0, 1, "%"), "live"))
        return g

    def set_uncertainty_from_ui(self):
        self.set_uncertainty(self.unc_pct.value(), self.unc_frac.value() / 100.0, self.unc_geom.isChecked(),
                             self.unc_start.value(), source="tab")

    def set_uncertainty(self, percent: float, fraction: float, geometry: bool, start_after: int, source=None):
        """Store the uncertainty settings and send them to a running training (used by the tab and the wizard)."""
        u = self.cfg.uncertainty
        u.percent, u.episode_fraction, u.include_geometry, u.start_after_steps = \
            float(percent), float(fraction), bool(geometry), int(start_after)
        if hasattr(self, "unc_pct") and source != "tab":
            for w_, val in ((self.unc_pct, u.percent), (self.unc_frac, u.episode_fraction * 100.0),
                            (self.unc_start, u.start_after_steps)):
                w_.blockSignals(True)
                w_.setValue(val)
                w_.blockSignals(False)
            self.unc_geom.blockSignals(True)
            self.unc_geom.setChecked(u.include_geometry)
            self.unc_geom.blockSignals(False)
        if self.trainer.running:
            self.trainer.send(cmd="set_uncertainty", percent=u.percent, fraction=u.episode_fraction,
                              geometry=u.include_geometry, start_after=u.start_after_steps)
            self.log(f"Uncertainty ±{u.percent:g} % on {u.episode_fraction * 100:.0f} % of episodes sent to the "
                     f"running training")

    def config_changed(self, kind: str):
        self.mark_dirty()
        if kind == "rebuild":
            self._rebuild_timer.start()
        elif isinstance(self.sim, BB8BalanceEnv):
            self.sim.cfg = self.cfg.copy()
            if kind == "live":
                self.sim.max_steps = int(round(self.cfg.episode.max_episode_s / self.sim.dt_ctrl))
                if self.cfg.disturbance.enabled and self.sim.push_next_t == math.inf:
                    self.sim._schedule_push()
            for env in self.grid_envs:
                env.cfg = self.cfg.copy()

    def rebuild_sim(self):
        """(Re)create the interactive simulation from the current configuration."""
        old_cam = (self.viewport.cam.distance, self.viewport.cam.azimuth, self.viewport.cam.elevation) \
            if self.viewport.model is not None else None
        try:
            if self.sim is not None and hasattr(self.sim, "close"):
                self.sim.close()
            mt = self.cfg.model_type
            if mt == "validation_rig":
                self.sim = ValidationRigSim(self.cfg)
            elif mt == "stepper_bench":
                self.sim = StepperBenchSim(self.cfg)
            elif mt == "custom" and self.cfg.custom.path:
                xml = import_custom_model(self.cfg)
                if self._is_bb8_xml(xml):
                    self.sim = BB8BalanceEnv(self.cfg, training=False)
                    self.sim.load_xml(xml)
                    self.sim.reset(seed=int(time.time()) % 100000)
                else:
                    self.sim = GenericSim(xml, self.cfg)
            else:
                self.sim = BB8BalanceEnv(self.cfg, training=False)
                self._reset_bb8()
        except Exception as e:
            self.error(e, "building the robot model")
            if not isinstance(self.sim, (BB8BalanceEnv, ValidationRigSim, GenericSim, StepperBenchSim)):
                self.cfg.model_type = "bb8"
                self.sim = BB8BalanceEnv(self.cfg, training=False)
                self._reset_bb8()
        self.recorder = TimelineRecorder(int(self.cfg.viewer.record_seconds * self.cfg.robot.control_hz))
        self.telemetry.clear()
        self.overlays.clear()
        self._attach_viewport(keep_camera=old_cam is not None)
        if old_cam:
            self.viewport.cam.distance, self.viewport.cam.azimuth, self.viewport.cam.elevation = old_cam
        if isinstance(self.sim, StepperBenchSim):
            c = self.viewport.cam            # close-up of the 42 mm motor, re-aimed when the mount / rotation changes
            c.lookat[:] = self.sim.view_center
            if getattr(self, "_last_model_type", None) != "stepper_bench":
                c.distance, c.azimuth, c.elevation = max(0.22, 2.4 * self.sim.view_size), 210, -20
            self.viewport.follow_body = -1
        self._last_model_type = self.cfg.model_type
        self._populate_tree()
        if isinstance(self.sim, ValidationRigSim):
            self.rig_info.setText(f"Sphere R={self.cfg.robot.ball_radius_m:.3f} m, wheel r={self.cfg.robot.wheel_radius_m * 1000:.1f} mm, "
                                  f"zenith {self.cfg.robot.zenith_angle_deg:.1f}°. Predicted ratio R/r = "
                                  f"{self.cfg.robot.ball_radius_m / self.cfg.robot.wheel_radius_m:.2f}")
        self.statusBar().showMessage(f"Model ready: {self.cfg.model_type}  zenith {self.cfg.robot.zenith_angle_deg:.1f}°", 4000)

    @staticmethod
    def _is_bb8_xml(xml: str) -> bool:
        return all(f'name="{n}"' in xml for n in ("ball", "head", "imu", "motor1", "target", "ball_geom"))

    def _attach_viewport(self, keep_camera=False):
        if isinstance(self.sim, StepperBenchSim):
            bid = -1                                     # fixed close-up camera on the motor
        else:
            bid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY,
                                    "test_ball" if isinstance(self.sim, ValidationRigSim) else "ball")
        self.viewport.set_model(self.sim.model, self.sim.data, keep_camera=keep_camera, follow_body=bid)
        self._model_version = getattr(self.sim, "model_version", 0)
        if isinstance(self.sim, BB8BalanceEnv) and self.sim.hfield_id >= 0:
            self.viewport.hfield_upload = self.sim.hfield_id

    def _reset_bb8(self):
        env: BB8BalanceEnv = self.sim
        opts = {"target": (self.tx.value(), self.ty.value()) if hasattr(self, "tx") else None,
                "target_enabled": self.target_cb.isChecked() if hasattr(self, "target_cb") else False}
        if opts["target"] is None:
            opts.pop("target")
        o, info = env.reset(seed=int(time.time() * 1000) % 2 ** 31, options=opts)
        self.last_obs_full = info["obs_full"]
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        if hasattr(self, "overlays"):
            self.overlays.clear()
        if env.model_version != getattr(self, "_model_version", -1):
            self._attach_viewport(keep_camera=True)
            self._populate_tree()
        elif env.hfield_dirty and env.hfield_id >= 0:
            self.viewport.hfield_upload = env.hfield_id
        env.hfield_dirty = False

    def reset_episode(self):
        if isinstance(self.sim, BB8BalanceEnv):
            self._reset_bb8()
        else:
            self.sim.reset()
        self.recorder.clear()
        self._go_live()

    def manual_push(self):
        if isinstance(self.sim, BB8BalanceEnv):
            az = np.random.uniform(0, 2 * np.pi)
            mag = max(1.0, self.cfg.disturbance.magnitude_n.nominal())
            self.sim.apply_push([mag * math.cos(az), mag * math.sin(az), 0], 0.1, self.cfg.disturbance.target_body)
            self.log(f"Manual push {mag:.1f} N @ {math.degrees(az):.0f}°")

    def toggle_sim(self):
        self.sim_running = not self.sim_running
        if self.sim_running and getattr(self, "_mirror_dirty", False) and isinstance(self.sim, BB8BalanceEnv):
            self._mirror_dirty = False         # the robot mirror moved the model: start the simulation fresh
            self.viewport.overlay = ""
            self._reset_bb8()
        if self.sim_running:
            self._go_live()
        else:
            self._capture_live()
        txt = "❚❚ Pause sim" if self.sim_running else "▶ Run sim"
        self.play_act.setText(txt)
        self.tl_play.setText("❚❚" if self.sim_running else "▶")
        self._last_tick = time.perf_counter()

    def _capture_live(self):
        d = self.sim.data
        self._live_state = (d.qpos.copy(), d.qvel.copy(), d.mocap_pos.copy(), d.time, d.act.copy())

    def _scrub_begin(self):
        if self.sim_running:
            self.toggle_sim()

    def _scrub(self, idx: int):
        if self.sim_running or not len(self.recorder) or idx >= len(self.recorder):
            return
        self.scrubbing = True
        fr = self.recorder.frames[idx]
        m, d = self.sim.model, self.sim.data
        if len(fr["qpos"]) == m.nq:
            d.qpos[:] = fr["qpos"]
            if len(fr["mocap"]) == len(d.mocap_pos):
                d.mocap_pos[:] = fr["mocap"]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
        self.viewport.overlay = "SCRUBBING (paused)"
        self.viewport.render_now()
        vals = fr["vals"]
        self.telemetry.set_cursor(fr["t"])
        self.tl_label.setText(f"t = {fr['t']:.2f} s  tilt {vals.get('tilt_deg', 0):.1f}°")

    def _go_live(self):
        if self._live_state is not None:
            m, d = self.sim.model, self.sim.data
            q, qv, mc, t, act = self._live_state
            if len(q) == m.nq:
                d.qpos[:], d.qvel[:], d.mocap_pos[:], d.act[:] = q, qv, mc, act
                d.time = t
                mujoco.mj_forward(m, d)
            self._live_state = None
        self.scrubbing = False
        if not self.sim_running:
            self.sim_running = True
            self.play_act.setText("❚❚ Pause sim")
            self.tl_play.setText("❚❚")
        self._last_tick = time.perf_counter()

    def _policy_action(self, obs_full: np.ndarray, n_act: int) -> np.ndarray:
        if self.policy is None:
            return np.zeros(n_act)
        try:
            a = np.asarray(self.policy(obs_full), dtype=np.float64)
        except Exception as e:
            self.log(f"Policy error ({e}); falling back to zero action")
            self.policy = None
            return np.zeros(n_act)
        idx = getattr(self.sim, "act_idx", None)
        if len(a) == 3 and idx is not None and n_act == len(idx) and n_act != 3:
            return a[idx]            # full 3-motor controllers on a masked action space
        out = np.zeros(n_act)
        out[:min(n_act, len(a))] = a[:n_act]
        return out

    def _sim_step(self):
        s = self.sim
        if isinstance(s, BB8BalanceEnv):
            a = self._policy_action(self.last_obs_full, s.action_space.shape[0])
            o, r, term, trunc, info = s.step(a)
            self.last_obs_full = info["obs_full"]
            ob = info["obs_full"]
            vals = {"tilt_deg": info["tilt_deg"], "roll_deg": math.degrees(ob[0]), "pitch_deg": math.degrees(ob[1]),
                    "yaw_deg": math.degrees(ob[2]), "gx": ob[3], "gy": ob[4], "gz": ob[5], "ax": ob[6], "ay": ob[7],
                    "az": ob[8], "cmd1": info["motor_cmd"][0], "cmd2": info["motor_cmd"][1],
                    "cmd3": info["motor_cmd"][2], "enc1": ob[9], "enc2": ob[10], "enc3": ob[11],
                    "tq1": info["motor_torque"][0], "tq2": info["motor_torque"][1], "tq3": info["motor_torque"][2],
                    "reward": r, "ball_x": info["ball_xy"][0], "ball_y": info["ball_xy"][1],
                    "target_x": info["target_xy"][0], "target_y": info["target_xy"][1],
                    "target_dist": info["target_dist"], "slip1": float(info["slip"][0]),
                    "slip2": float(info["slip"][1]), "slip3": float(info["slip"][2]),
                    "push_n": float(np.linalg.norm(info["push_force"])),
                    "missed_steps": float(info["missed_steps"].sum())}
            self.recorder.add(info["time"], s.data.qpos, s.data.mocap_pos, vals)
            self.overlays.record(info["ball_xy"])
            if term or trunc:
                st = info.get("episode_stats", {})
                self.log(f"Episode end: {'FALL' if st.get('fallen') else 'timeout'}  survival "
                         f"{st.get('survival_s', 0):.2f}s  return {st.get('return', 0):.1f}")
                if self.cfg.episode.auto_reset_on_fall or trunc:
                    self._reset_bb8()
                    self.recorder.clear()
                else:
                    self.toggle_sim()
        elif isinstance(s, ValidationRigSim):
            t = s.step(self.rig_cmd, self.cfg.robot.frame_skip * self.cfg.robot.sim_timestep_s)
            vals = {k: float(v) for k, v in t.items() if k != "time"}
            self.recorder.add(t["time"], s.data.qpos, s.data.mocap_pos, vals)
            self.viewport.overlay = (f"cmd {t['cmd_rads']:.1f} rad/s | enc {t['enc_vel_rads']:.2f} | torque "
                                     f"{t['motor_torque_nm']:.3f}/{t['torque_limit_nm']:.3f} N·m | sphere "
                                     f"{t['ball_speed_meas_rads']:.2f} vs {t['ball_speed_pred_rads']:.2f} rad/s | "
                                     f"slip {t['slip_ratio'] * 100:.1f}%")
        elif isinstance(s, StepperBenchSim):
            vals = self.bench_panel.tick(s)
            if vals:
                self.recorder.add(s.motor.t, s.data.qpos, s.data.mocap_pos, vals)
                self.viewport.overlay = (f"cmd {vals['cmd_rads']:6.2f} rad/s | encoder {vals['enc_vel_rads']:6.2f} rad/s"
                                         f" | lag {vals['lag_full_steps']:5.2f} full steps"
                                         f"{' | LIVE HARDWARE' if self.bench_link else ''}")
            elif self.bench_link is not None:
                self.viewport.overlay = "LIVE HARDWARE: shaft angle from the real AS5600 encoder"
        elif isinstance(s, GenericSim):
            a = self._policy_action(s.observe(), 3) if s.n_motor else np.zeros(3)
            s.step(a)
            self.recorder.add(s.data.time, s.data.qpos, s.data.mocap_pos, {"t_sim": s.data.time})

    def _tick(self):
        now = time.perf_counter()
        dt = min(now - self._last_tick, 0.1)
        self._last_tick = now
        mode = self.cfg.viewer.mode
        if self.sim_running and not self.scrubbing and self.sim is not None and mode != "headless":
            ctrl_dt = self.cfg.robot.frame_skip * self.cfg.robot.sim_timestep_s
            self._acc += dt * self.speed
            n = 0
            while self._acc >= ctrl_dt and n < 40:
                try:
                    if mode == "single":
                        self._sim_step()
                    else:
                        self._grid_step()
                except Exception as e:
                    self.toggle_sim()
                    self.error(e, "running the simulation (paused)")
                    break
                self._acc -= ctrl_dt
                n += 1
            if n >= 40:
                self._acc = 0.0
        if mode == "single":
            if isinstance(self.sim, BB8BalanceEnv):
                if self.sim.model_version != self._model_version:
                    self._attach_viewport(keep_camera=True)
                if not self.scrubbing:
                    self.viewport.overlay = (f"{self.fps:4.0f} FPS | t {self.sim.data.time:6.2f}s | tilt "
                                             f"{math.degrees(self.sim.head_tilt()):5.1f}° | policy: {self.policy_source}"
                                             f"{' | target ON' if self.sim.target_enabled else ''}")
            self.viewport.render_now()
        elif mode == "grid" and not self.trainer.running:
            for i, env in enumerate(self.grid_envs):
                self.grid.update_slot(i, env.get_render_state(), model=env.model, data=env.data)
        self._fps_frames += 1
        if now - self._fps_t > 1.0:
            self.fps = self._fps_frames / (now - self._fps_t)
            self._fps_frames, self._fps_t = 0, now
        if now - self._last_plot > 0.1:
            self._last_plot = now
            if not self.scrubbing and mode == "single":
                self.telemetry.refresh(self.recorder.arrays(), live=self.sim_running)
                n = len(self.recorder)
                self.slider.blockSignals(True)
                self.slider.setRange(0, max(0, n - 1))
                if self.sim_running:
                    self.slider.setValue(max(0, n - 1))
                self.slider.blockSignals(False)
                if n:
                    self.tl_label.setText(f"t = {self.recorder.frames[-1]['t']:.2f} s  ({n} frames)")
            self.train_plots.refresh()

    # --------------------------------------------------------------- modes
    def set_mode(self, mode: str):
        self.cfg.viewer.mode = mode
        self.mode_actions[mode].setChecked(True)
        if mode == "single":
            self.stack.setCurrentWidget(self.viewport)
            self._release_local_grid()
        elif mode == "grid":           # only real training agents: no demo robots that look like training
            self._release_local_grid()
            if self.trainer.running:
                self.stack.setCurrentWidget(self.grid)
                self.grid.set_count(self.grid_count.value())
            else:
                self.grid.release()
                self.stack.setCurrentWidget(self.grid_idle)
        elif mode == "console":           # no OpenGL at all: per-agent data from the worker
            self.stack.setCurrentWidget(self.console)
            self.viewport.release()
            self.grid.release()
            self._release_local_grid()
        else:
            self.stack.setCurrentWidget(self.headless_lbl)
            self.viewport.release()
            self.grid.release()
            self._release_local_grid()
        self.trainer.send(cmd="set_visual", on=(mode == "grid"), count=self.grid_count.value())
        self.trainer.send(cmd="set_console", on=(mode == "console"))
        for w_ in (getattr(self, "viewport_bar", None), getattr(self, "timeline_w", None)):
            if w_ is not None:                    # camera bar + timeline only make sense with the 3D view
                w_.setVisible(mode == "single")
        if hasattr(self, "tb_show"):
            self.tb_show.setText("Back to 3D view" if mode == "console" else "Training console")
        self.statusBar().showMessage(f"Mode: {mode}", 3000)

    def _grid_count_changed(self, n):
        self.cfg.viewer.grid_count = n
        if self.cfg.viewer.mode == "grid":
            self.set_mode("grid")

    def _build_local_grid(self):
        self._release_local_grid()
        if self.cfg.model_type != "bb8":
            return
        n = self.grid_count.value()
        if len(self.grid.slots) != n:
            self.grid.set_count(n)
        for i in range(n):
            env = BB8BalanceEnv(self.cfg, seed=1000 + i, training=False)
            env.reset(seed=int(time.time()) + i)
            env._last_obs = env._observe()
            self.grid_envs.append(env)

    def _release_local_grid(self):
        for e in self.grid_envs:
            e.close()
        self.grid_envs = []

    def _grid_step(self):
        for env in self.grid_envs:
            a = self._policy_action(env._last_obs, env.action_space.shape[0])
            o, r, term, trunc, info = env.step(a)
            env._last_obs = info["obs_full"]
            if term or trunc:
                env.reset()
                env._last_obs = env._observe()

    # -------------------------------------------------------------- target
    def _target_changed(self, *_):
        on = self.target_cb.isChecked()
        self.cfg.episode.target_enabled = on
        x, y = self.tx.value(), self.ty.value()
        if isinstance(self.sim, BB8BalanceEnv):
            self.sim.set_target(x, y, on)
        for env in self.grid_envs:
            env.set_target(x, y, on)
        if self.trainer.running:
            self.trainer.send(cmd="set_target", x=x, y=y, enabled=on)

    def on_target_picked(self, x, y):
        self.tx.blockSignals(True)
        self.ty.blockSignals(True)
        self.tx.setValue(x)
        self.ty.setValue(y)
        self.tx.blockSignals(False)
        self.ty.blockSignals(False)
        if not self.target_cb.isChecked():
            self.target_cb.setChecked(True)  # triggers _target_changed
        else:
            self._target_changed()

    # ------------------------------------------------------------ inspector
    def _populate_tree(self):
        self.tree.blockSignals(True)
        self.tree.clear()
        m = self.sim.model
        items = {}
        bold = QtGui.QFont()
        bold.setBold(True)
        for b in list_model_tree(m):
            it = QtWidgets.QTreeWidgetItem([b["name"], str(b["id"])])
            it.setData(0, Qt.UserRole, ("body", b["id"]))
            it.setFont(0, bold)
            for gid, gname in b["geoms"]:
                gi = QtWidgets.QTreeWidgetItem([f"◇ {gname}", str(gid)])
                gi.setData(0, Qt.UserRole, ("geom", gid))
                it.addChild(gi)
            parent = items.get(b["parent"]) if b["id"] != 0 else None
            (parent.addChild(it) if parent is not None else self.tree.addTopLevelItem(it))
            items[b["id"]] = it
        self.tree.expandToDepth(1)
        self.tree.blockSignals(False)
        bodies = [""] + [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(1, m.nbody)]
        joints = [""] + [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(m.njnt)
                         if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        for cbx, items_ in ((self.bind_imu, bodies), (self.bind_ball, bodies)):
            cbx.clear()
            cbx.addItems([x for x in items_ if x is not None])
        for cbx in self.bind_wheels:
            cbx.clear()
            cbx.addItems(joints)

    def _tree_selected(self):
        its = self.tree.selectedItems()
        if not its:
            return
        kind, i = its[0].data(0, Qt.UserRole)
        if kind == "body":
            self.on_body_selected(i, -1, from_tree=True)
        else:
            self.on_body_selected(int(self.sim.model.geom_bodyid[i]), i, from_tree=True)

    def _subtree_geoms(self, body: int) -> set:
        m = self.sim.model
        bodies = {body}
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p == body:
                    bodies.add(b)
                    break
                p = m.body_parentid[p]
        return {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies}

    def on_body_selected(self, body: int, geom: int, from_tree: bool = False):
        self.selected = (body, geom)
        if body <= 0 and geom < 0:
            self.viewport.highlight_geoms = set()
            self._fill_props(None, None)
            self.viewport.render_now()
            return
        if geom >= 0 and from_tree:
            self.viewport.highlight_geoms = {geom}
        else:
            self.viewport.highlight_geoms = self._subtree_geoms(body) if body > 0 else {geom}
        m = self.sim.model
        if geom >= 0 and (from_tree or body <= 0):
            self._fill_props("geom", geom)
        else:
            self._fill_props("body", body)
        if not from_tree:
            self.cfg_tabs.setCurrentIndex(self.cfg_tabs.count() - 1)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            hits = self.tree.findItems(name, Qt.MatchExactly | Qt.MatchRecursive, 0)
            if hits:
                self.tree.blockSignals(True)
                self.tree.setCurrentItem(hits[0])
                self.tree.blockSignals(False)
        self.viewport.render_now()

    def _fill_props(self, kind, i):
        while self.prop_form.rowCount():
            self.prop_form.removeRow(0)
        self.prop_edits = {}
        self._prop_target = (kind, i)
        if kind is None:
            self.xml_edit.setPlainText("")
            return
        m = self.sim.model
        if kind == "body":
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
            fields = {"mass": [m.body_mass[i]], "pos": m.body_pos[i], "ipos": m.body_ipos[i],
                      "inertia": m.body_inertia[i]}
            tag = "body"
        else:
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
            fields = {"friction": m.geom_friction[i], "size": m.geom_size[i], "pos": m.geom_pos[i],
                      "rgba": m.geom_rgba[i]}
            tag = "geom"
        self.prop_form.addRow(QtWidgets.QLabel(f"<b>{kind}</b>: {name}"))
        for k, val in fields.items():
            e = QtWidgets.QLineEdit(" ".join(f"{float(x):.6g}" for x in np.atleast_1d(val)))
            self.prop_form.addRow(k, e)
            self.prop_edits[k] = e
        self._prop_name = name
        xml = getattr(self.sim, "xml", "")
        el = self._find_xml_element(xml, tag, name)
        self.xml_edit.setPlainText(ET.tostring(el, encoding="unicode") if el is not None
                                   else f"<!-- <{tag} name='{name}'> not found in source XML -->")

    @staticmethod
    def _find_xml_element(xml: str, tag: str, name: str):
        try:
            root = ET.fromstring(xml)
        except Exception:
            return None
        for el in root.iter(tag):
            if el.get("name") == name:
                return el
        return None

    def apply_properties(self):
        kind, i = getattr(self, "_prop_target", (None, None))
        if kind is None:
            return
        m = self.sim.model
        try:
            for k, e in self.prop_edits.items():
                vals = np.array([float(x) for x in e.text().split()])
                arr = getattr(m, f"{kind}_{k}")
                if vals.size != np.atleast_1d(arr[i]).size:
                    raise ValueError(f"{k}: expected {np.atleast_1d(arr[i]).size} values")
                if isinstance(self.sim, BB8BalanceEnv):
                    self.sim.set_override(kind, self._prop_name, k, vals if vals.size > 1 else vals[0])
                else:
                    arr[i] = vals if vals.size > 1 else vals[0]
            mujoco.mj_setConst(m, self.sim.data)
            mujoco.mj_forward(m, self.sim.data)
            self.log(f"Applied live properties to {kind} '{self._prop_name}' (persist across resets)")
            self.viewport.render_now()
        except Exception as ex:
            self.error(ex, "applying the property")

    def apply_xml(self):
        text = self.xml_edit.toPlainText().strip()
        src = getattr(self.sim, "xml", "")
        try:
            if text.startswith("<mujoco"):
                new_xml = text
            else:
                snippet = ET.fromstring(text)
                root = ET.fromstring(src)
                parent_map = {c: p for p in root.iter() for c in p}
                kind, i = getattr(self, "_prop_target", (None, None))
                target = None
                for el in root.iter(snippet.tag):
                    if el.get("name") == snippet.get("name") or el.get("name") == getattr(self, "_prop_name", None):
                        target = el
                        break
                if target is None:
                    raise ValueError("Could not locate the element to replace (name changed?)")
                par = parent_map[target]
                idx = list(par).index(target)
                par.remove(target)
                par.insert(idx, snippet)
                new_xml = ET.tostring(root, encoding="unicode")
            self._load_xml(new_xml)
            self.log("XML applied and model recompiled")
        except Exception as ex:
            self.error(ex, "applying the XML")

    def _load_xml(self, xml: str):
        if isinstance(self.sim, BB8BalanceEnv) and self._is_bb8_xml(xml):
            self.sim.load_xml(xml)
            self._reset_bb8()
        else:
            self.sim = GenericSim(xml, self.cfg)
        self.recorder.clear()
        self._attach_viewport(keep_camera=True)
        self._populate_tree()

    def show_full_xml(self):
        self.xml_edit.setPlainText(getattr(self.sim, "xml", ""))

    def revert_xml(self):
        if isinstance(self.sim, BB8BalanceEnv):
            self.sim.load_xml(None)
        self.rebuild_sim()

    def apply_bindings(self):
        if self.cfg.model_type != "custom" or not self.cfg.custom.path:
            QtWidgets.QMessageBox.information(self, "Bindings", "Bindings apply to imported custom models.")
            return
        c = self.cfg.custom
        c.imu_body = self.bind_imu.currentText()
        c.ball_body = self.bind_ball.currentText()
        c.wheel_joints = [cb.currentText() for cb in self.bind_wheels]
        self.rebuild_sim()
        self.log(f"Bound IMU='{c.imu_body}', ball='{c.ball_body}', wheels={c.wheel_joints}")

    # ------------------------------------------------------- model switcher
    def _model_changed(self, idx: int):
        if idx == 2:
            if not self.cfg.custom.path and not self.import_model():
                self.model_combo.setCurrentIndex(1)
                return
            self.cfg.model_type = "custom"
        else:
            self.cfg.model_type = {0: "validation_rig", 1: "bb8", 3: "stepper_bench"}[idx]
        if self.cfg.model_type != "bb8" and self.cfg.viewer.mode == "grid":
            self.set_mode("single")
        self.rebuild_sim()
        if self.cfg.model_type == "stepper_bench":
            self.cfg_tabs.setCurrentWidget(self._bench_tab)

    def import_model(self) -> bool:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import robot model", "",
                                                        "Robot models (*.xml *.urdf *.stl *.obj);;All files (*)")
        if not path:
            return False
        c = self.cfg.custom
        c.path = path
        ext = os.path.splitext(path)[1].lower()
        if ext in (".stl", ".obj"):
            mode, ok = QtWidgets.QInputDialog.getItem(
                self, "Mesh import", "Use mesh as:", ["BB-8 head shell on parametric robot (visual)",
                                                      "Standalone free body"], 0, False)
            if not ok:
                return False
            c.import_mode = "head_shell" if mode.startswith("BB-8") else "standalone"
            scale, ok = QtWidgets.QInputDialog.getItem(self, "Mesh units", "Mesh units:",
                                                       ["millimetres (scale 0.001)", "metres (scale 1)"], 0, False)
            c.mesh_scale = 0.001 if scale.startswith("milli") else 1.0
        else:
            c.import_mode = "standalone"
        c.imu_body, c.ball_body, c.wheel_joints = "", "", ["", "", ""]
        self.cfg.model_type = "custom"
        self.model_combo.setCurrentIndex(2)
        self.rebuild_sim()
        self.log(f"Imported {path}. Bind IMU/ball/wheel joints in the Inspector tab to drive it with a policy.")
        return True

    # -------------------------------------------------------------- policy
    def set_policy(self, source: str):
        ws = os.path.abspath(self.cfg.workspace_dir)
        try:
            if source == "zero":
                self.policy = None
            elif source == "classical":
                self.policy = controller_from_config(self.cfg)
            elif source == "bc":
                p = os.path.join(ws, "bc_policy.onnx")
                if not os.path.isfile(p):
                    QtWidgets.QMessageBox.information(self, "No warm-start policy yet",
                                                      "bc_policy.onnx is created when training starts with the "
                                                      "behaviour-cloning warm start.")
                    return
                self.policy = PolicyRunner(onnx_path=p)
            elif source.startswith("plugin:"):
                hook = load_plugins(self.cfg).controllers.get(source[7:])
                if hook is None:
                    raise ValueError(f"plugin controller '{source[7:]}' is not loaded")
                self.policy = hook.fn(self.cfg)
            elif source == "initial":
                self.policy = PolicyRunner(onnx_path=ensure_initial_policy(self.cfg))
            elif source == "best":
                p = os.path.join(ws, "best_policy.onnx")
                if not os.path.isfile(p):
                    QtWidgets.QMessageBox.information(self, "No trained model yet",
                                                      "No model has been trained yet. Start a training run first; "
                                                      "the best model appears here while it trains.")
                    self.policy_combo.setCurrentIndex(max(0, self.policy_combo.findData(self.policy_source)))
                    return
                self.policy = PolicyRunner(onnx_path=p)
            elif source == "file":
                p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load ONNX policy", ws, "ONNX (*.onnx)")
                if not p:
                    return
                self.policy = PolicyRunner(onnx_path=p)
            self.policy_source = source
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            self.update_viewport_badges()
            src = getattr(self.policy, "source", type(self.policy).__name__) if self.policy is not None else ""
            self.log(f"Viewport policy: {source}" + (f" ({src})" if src else ""))
        except Exception as e:
            self.error(e, "loading the policy")

    # ------------------------------------------------------------- training
    def start_training(self):
        if self.trainer.running:
            return
        bench = is_bench_task(self.cfg)
        if self.cfg.model_type not in ("bb8", "stepper_bench"):
            QtWidgets.QMessageBox.information(
                self, "Training", "Training works with the 'Parametric BB-8 Ballbot' (balancing) and the "
                                  "'Stepper Bench' (motor control) models. Switch the model selector to one of them.")
            return
        snap_path = os.path.join(task_workspace(self.cfg), "initial_policy.json")
        need_new = True
        if os.path.isfile(snap_path):
            s = PolicySnapshot.load_json(snap_path)
            from rl_onnx_cpp_engine import _io_spec
            names, _sc, acts = _io_spec(self.cfg)
            need_new = (s.layer_sizes()[1:-1] != list(self.cfg.network.hidden_layers) or
                        s.obs_names != names or s.n_act != len(acts))
        if need_new:
            ensure_initial_policy(self.cfg, force=True)
            self.log("Generated new initial_policy.onnx for the current architecture")
        self.train_plots.clear()
        self.train_plots.set_task(self.cfg.bench_rl.task if bench else "")
        if bench:
            self.log(f"Training the STEPPER BENCH ({self.cfg.bench_rl.task} task) - results in "
                     f"{task_workspace(self.cfg)}")
        self.console.reset(fall_deg=self.cfg.episode.fall_tilt_deg)
        self.trainer.start(self.cfg, resume_path=self.resume_path, session_dir=self.loaded_session_dir)
        self.trainer.send(cmd="set_console", on=self.cfg.viewer.mode == "console")
        self._save_thumbnail(self.trainer.session_dir)
        self._write_session_meta(self.trainer.session_dir)
        self.trainer.send(cmd="set_visual", on=self.cfg.viewer.mode == "grid", count=self.grid_count.value())
        if self.cfg.viewer.mode == "grid":
            self._release_local_grid()
            self.stack.setCurrentWidget(self.grid)
            self.grid.set_count(self.grid_count.value())
        self.progress.setRange(0, self.cfg.training.total_timesteps)
        self._train_total, self._train_ts = int(self.cfg.training.total_timesteps), 0
        self.log(f"Training started ({self.cfg.training.algorithm}, {self.cfg.training.n_envs} envs, "
                 f"{len(allowed_cores(self.cfg.resources.cpu_percent))} cores)"
                 + (f", resuming {self.resume_path}" if self.resume_path else ""))
        self.resume_path = None
        self._update_train_buttons()
        self._banner_start(f"{self.cfg.training.algorithm}, {self.cfg.training.n_envs} parallel environments"
                           + (", stepper bench" if bench else "")
                           + (f", parameter uncertainty ±{self.cfg.uncertainty.percent:g} %"
                              if self.cfg.uncertainty.percent > 0 else ""))
        self.right_tabs.setCurrentWidget(self.train_plots)

    def pause_training(self):
        self.trainer.pause()
        self.train_lbl.setText("Pausing (checkpoint)…")

    def resume_training(self):
        self.trainer.resume()

    def stop_training(self):
        self.trainer.stop()
        self.train_lbl.setText("Stopping (saving final checkpoint)…")

    def _update_train_buttons(self):
        run = self.trainer.running
        self.btn_start.setEnabled(not run)
        self.btn_stop.setEnabled(run)

    def _request_worker(self, cmd: str, ack_types, callback: Callable[[bool], None], timeout_s: float = 20.0):
        """Send a command to the training worker and call ``callback(acked)`` once it confirms
        (non-blocking replacement for sleep-and-hope)."""
        self._req_id = getattr(self, "_req_id", 0) + 1
        rid = self._req_id
        if not hasattr(self, "_pending"):
            self._pending = {}
        self._pending[rid] = (tuple(ack_types), callback)
        self.trainer.send(cmd=cmd, req=rid)
        self.statusBar().showMessage(f"Waiting for the training worker ({cmd})…")

        def timeout():
            item = self._pending.pop(rid, None)
            if item:
                item[1](False)
        QTimer.singleShot(int(timeout_s * 1000), timeout)

    def _poll_trainer(self):
        if self.trainer.msg_q is None:
            return
        latest_frames = None
        for m in self.trainer.poll():
            t = m.get("type")
            if t != "frames":
                self.console.on_message(m)
            rid = m.get("req")
            if rid is not None and rid in getattr(self, "_pending", {}) and t in self._pending[rid][0]:
                _, cb = self._pending.pop(rid)
                QTimer.singleShot(0, lambda cb=cb: cb(True))
                self.statusBar().clearMessage()
            if t == "frames":
                latest_frames = m if latest_frames is None else {**m, "xml": {**latest_frames["xml"], **m["xml"]}}
            elif t == "episode":
                self.train_plots.add(m)
                self._tb["episodes"] = self._tb.get("episodes", 0) + 1
                if self._tb["episodes"] % 10 == 1:
                    self._banner_detail()
            elif t == "status":
                if "timesteps" in m:
                    self._train_ts = int(m["timesteps"])
                    self.progress.setValue(min(m["timesteps"], self.progress.maximum()))
                fps = f"  {m['fps']:.0f} steps/s" if "fps" in m else ""
                diff = f"  difficulty {self._difficulty:.2f}" if getattr(self, "_difficulty", None) is not None else ""
                self._train_lbl_text = f"{m.get('state', '')}  {m.get('timesteps', 0):,} steps{fps}{diff}"
                self.train_lbl.setText(self._train_lbl_text)
                self._banner_status(m)
            elif t == "curriculum":
                self._difficulty = m["difficulty"]
                self.train_plots.add_marker(m.get("timesteps", 0), m["difficulty"])
                if m.get("levels"):
                    self.train_plots.add_levels(m.get("timesteps", 0), m["levels"])
            elif t == "uncertainty":
                self.train_plots.add_marker(m.get("timesteps", 0), None, f"±{m['percent']:g}%")
                self.train_plots.add_uncertainty(m.get("timesteps", 0), m["percent"] if m.get("active", True) else 0.0)
            elif t == "warm_start":
                self.log(f"Warm start done in {m['seconds']:.0f}s: cloned policy survives "
                         f"{m['mean_survival_s']:.1f}/{m['max_episode_s']:.0f}s "
                         f"(falls {m['falls']}/{m['episodes']}) - RL fine-tuning starts now")
            elif t == "eval" and "error_unit" in m:
                self.log(f"Evaluation @ {m['timesteps']:,} (difficulty {m['difficulty']:.2f}): stalls "
                         f"{m['falls']}/{m['episodes']}, tracking error {m['rms_error']:.1f} {m['error_unit']} rms, "
                         f"score {m['score']:.1f}{'  ★ new best' if m['improved'] else ''}")
            elif t == "eval":
                self._tb["eval"] = (f"last evaluation: survives {m['mean_survival_s']:.1f} of "
                                    f"{m['max_episode_s']:.0f} s, falls {m['falls']}/{m['episodes']}"
                                    + ("  (new best)" if m['improved'] else ""))
                self._banner_detail()
                worst = (f" (exact robot {m['score_nominal']:.1f}, shifted robots {m['score_perturbed']:.1f}: "
                         f"the worse one counts)" if "score_perturbed" in m else "")
                self.log(f"Evaluation @ {m['timesteps']:,} (difficulty {m['difficulty']:.2f}): survival "
                         f"{m['mean_survival_s']:.1f}/{m['max_episode_s']:.0f}s, falls {m['falls']}/{m['episodes']}, "
                         f"drift {m['mean_drift_m']:.2f} m, score {m['score']:.1f}{worst}"
                         f"{'  ★ new best' if m['improved'] else ''}")
            elif t == "best":
                self.refresh_model_state()
                self.log(f"★ New best policy (eval score {m['mean_return']:.1f} @ {m['timesteps']:,}) -> {m['path']}")
                if self.policy_source == "best":
                    self.set_policy("best")
            elif t == "checkpoint":
                self.log(f"Checkpoint [{m['tag']}] {m['path']}")
            elif t == "log":
                self.log(m["text"])
            elif t == "resources":
                self._worker_res = m
            elif t == "error":
                self._banner_finished("Training stopped with an error", "See the Log tab; the last checkpoint is "
                                                                        "kept in the session folder.")
                self.error(m["trace"], "training")
            elif t == "finished":
                self.log("Training worker finished")
                self._banner_finished()
                QTimer.singleShot(500, self._trainer_finished)
        if latest_frames and self.cfg.viewer.mode == "grid":
            for i, st in enumerate(latest_frames["states"]):
                self.grid.update_slot(i, st, xml=latest_frames["xml"].get(i))
        self._update_train_buttons()

    def _trainer_finished(self):
        if self.trainer.proc is not None and not self.trainer.proc.is_alive():
            self.trainer.proc.join(timeout=1)
        if not self.trainer.running:
            self._banner_finished()
        self.refresh_model_state()
        self._update_train_buttons()
        if self.cfg.viewer.mode == "grid":
            self.set_mode("grid")             # back to the "nothing is training" page

    def save_session_dialog(self):
        ws = os.path.abspath(self.cfg.workspace_dir)
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save session into folder",
                                                       os.path.join(ws, "sessions"))
        if not d:
            return
        target = os.path.join(d, f"session_{timestamp()}") if os.path.basename(d) == "sessions" else d
        if self.trainer.running:
            # wait (without freezing the UI) until the worker confirms the checkpoint was written
            self._request_worker("save", ("checkpoint",), lambda ok: self._finish_save_session(target, ok))
            return
        self._finish_save_session(target, True)

    def _finish_save_session(self, target: str, acked: bool):
        if not acked:
            self.log("Worker did not confirm the checkpoint in time (warm start running?) - saving the last one")
        extra = {}
        src = self.trainer.session_dir
        if src and os.path.isdir(src) and os.path.abspath(src) != os.path.abspath(target):
            os.makedirs(target, exist_ok=True)
            for f in ("latest_model.zip", "best_model.zip", "training_progress.csv"):
                if os.path.isfile(os.path.join(src, f)):
                    shutil.copy2(os.path.join(src, f), os.path.join(target, f))
            extra["source_session"] = src
        save_session(self.cfg, target, extra)
        os.makedirs(target, exist_ok=True)
        self._write_session_meta(target)
        self._save_thumbnail(target)
        self.recorder.to_csv(os.path.join(target, "interactive_telemetry.csv"))
        self.log(f"Session saved -> {target}")

    def load_session_dialog(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Load session folder",
                                                       os.path.join(os.path.abspath(self.cfg.workspace_dir), "sessions"))
        if d:
            self.load_session_dir(d)

    def load_session_dir(self, d: str) -> bool:
        """Load a saved training session: its configuration, and 'Start' continues from its last model."""
        if self.trainer.running:
            QtWidgets.QMessageBox.information(self, "Training is running",
                                              "Stop the running training before opening another session.")
            return False
        try:
            cfg, model = load_session(d)
        except Exception as e:
            self.error(e, "loading the session")
            return False
        theme, ws = self.cfg.viewer.theme, self.cfg.workspace_dir
        self.cfg = cfg
        self.cfg.viewer.theme, self.cfg.workspace_dir = theme, ws
        self.resume_path = model
        self.loaded_session_dir = d
        self._loading_project = True
        self._rebuild_config_ui()
        self.model_combo.setCurrentIndex(MODEL_INDEX.get(self.cfg.model_type, 1))
        self.rebuild_sim()
        self._loading_project = False
        self.log(f"Session loaded from {d}" + (f"; 'Start' resumes from {model}" if model else ""))
        self.project_path = None              # a session is opened like an unsaved project; Save makes it one
        self.project_meta = {"name": os.path.basename(d.rstrip('/\\'))}
        self.mark_dirty(False)
        return True

    # --------------------------------------------------------------- start window
    def show_start_window(self, *_):
        """The start window (also File -> Start window): new model, or a saved session from the browser."""
        dlg = StartWindow(self, self.cfg.workspace_dir, self.settings, APP_NAME, APP_VERSION,
                          dark=self.cfg.viewer.theme == "dark")
        self._start_dlg = dlg
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.apply_start_choice(*dlg.choice)
        return dlg.choice

    def apply_start_choice(self, action: Optional[str], path: Optional[str] = None):
        if action == "new":
            self._loading_project = True
            try:
                self._replace_config(default_config(), "new BB-8 model")
            finally:
                self._loading_project = False
            self.model_combo.setCurrentIndex(MODEL_INDEX["bb8"])
            self.resume_path = self.loaded_session_dir = None
            self.project_path, self.project_meta = None, {}
            self.mark_dirty(False)
        elif action == "project" and path:
            self.open_preset(path)
        elif action == "bench":
            self.model_combo.setCurrentIndex(MODEL_INDEX["stepper_bench"])
            self._model_changed(MODEL_INDEX["stepper_bench"])
        elif action == "wizard":
            self.open_setup_wizard()
        elif action == "wizard_session" and path:
            self.open_setup_wizard(session_path=path)
        elif action == "preset" and path:
            self.open_preset(path)
        elif action == "open_preset_dialog":
            self.open_preset()
        elif action == "open_folder_dialog":
            self.load_session_dialog()
        elif action in ("session", "resume") and path:
            if self.load_session_dir(path) and action == "resume":
                self.start_training()

    def _write_session_meta(self, folder: Optional[str], extra: Optional[dict] = None) -> None:
        """session.json: which project a training run belongs to (shown in the start window)."""
        if not folder:
            return
        try:
            os.makedirs(folder, exist_ok=True)
            p = os.path.join(folder, "session.json")
            meta = json.load(open(p)) if os.path.isfile(p) else {}
            meta.update({"schema_version": 1, "project": self.project_path, "project_name": self.project_name(),
                         **(extra or {})})
            meta.setdefault("started", timestamp())
            with open(p, "w") as f:
                json.dump(meta, f, indent=2)
        except (OSError, ValueError):
            pass

    def _save_thumbnail(self, folder: Optional[str], filename: str = THUMB_FILE) -> None:
        """Picture of the current model for the start window's session browser."""
        if not folder or self.viewport.model is None:
            return
        try:
            os.makedirs(folder, exist_ok=True)
            img = render_offscreen(self.viewport.model, self.viewport.data, self.viewport.cam, 352, 220,
                                   self.viewport.opt)
            save_png(img, os.path.join(folder, filename))
        except Exception:          # a missing picture must never break training or saving
            pass

    # --------------------------------------------------------------- export
    def _best_or_initial(self) -> Optional[str]:
        ws = os.path.abspath(self.cfg.workspace_dir)
        p = os.path.join(ws, "best_policy.onnx")
        if os.path.isfile(p):
            return p
        QtWidgets.QMessageBox.information(
            self, "No trained model yet",
            "There is nothing to export yet: no model has been trained in this workspace.\n\n"
            "Train one first: Training tab → Start training (or the training setup wizard). The best model is "
            "saved automatically while training runs.")
        return None

    def export_best_onnx(self):
        if self.trainer.running:
            self._request_worker("export_best", ("best",), lambda ok: self._finish_export_best(ok))
            return
        self._finish_export_best(True)

    def _finish_export_best(self, acked: bool):
        if not acked:
            self.log("Worker did not confirm a fresh export in time - exporting the last best_policy.onnx")
        src = self._best_or_initial()
        if not src:
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export best policy", f"bb8_policy_{timestamp()}.onnx",
                                                       "ONNX (*.onnx)")
        if dst:
            shutil.copy2(src, dst)
            js = os.path.splitext(src)[0] + ".json"
            if os.path.isfile(js):
                shutil.copy2(js, os.path.splitext(dst)[0] + ".json")
            self.log(f"Exported {src} -> {dst}")

    def _current_snapshot(self) -> Optional[PolicySnapshot]:
        src = self._best_or_initial()
        if not src:
            return None
        js = os.path.splitext(src)[0] + ".json"
        return PolicySnapshot.load_json(js) if os.path.isfile(js) else load_onnx_snapshot(src)

    def export_cpp(self, folder: Optional[str] = None, guide: Optional[bool] = None, show: Optional[bool] = None):
        """C++ export. Without arguments a small dialog asks for the folder and whether to add the guide."""
        if isinstance(folder, bool):        # called from a button / menu: Qt passes `checked` as first argument
            folder = None
        snap = self._current_snapshot()
        if snap is None:
            return None
        if folder is None:
            dlg = ExportCppDialog(self, os.path.join(os.path.abspath(self.cfg.workspace_dir), "exports"), self.settings)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return None
            folder, g, sh = dlg.result_values()
            guide = g if guide is None else guide
            show = sh if show is None else show
        if not folder:
            return None
        files = generate_cpp(snap, folder)
        self.log(f"C++ policy written: {files['cpp']} , {files['h']}")
        if guide:
            files.update(write_cpp_guide(snap, folder, self.cfg))
            self.log(f"Implementation guide written: {files['guide']} (+ example_main.cpp, io_diagram.svg)")
            if show:
                self.show_cpp_guide(snap, folder)
        return files

    def open_sensitivity(self, *_):
        dlg = SensitivityDialog(self)
        dlg.show()
        self._sens_dlg = dlg
        return dlg

    def show_cpp_guide(self, snap=None, folder: Optional[str] = None):
        """Help -> Using the C++ policy: the guide for the current best policy (nothing is written)."""
        if isinstance(snap, bool):          # menu action passes `checked`
            snap = None
        note = None
        if snap is None:                    # preview: best policy if there is one, else the interface only
            ws = os.path.abspath(self.cfg.workspace_dir)
            src = os.path.join(ws, "best_policy.onnx")
            if not os.path.isfile(src):
                src = ensure_initial_policy(self.cfg)
                note = ("No model has been trained yet. This shows the interface (inputs, outputs, timing) that "
                        "every exported policy of this configuration has; train a model to export one.")
            js = os.path.splitext(src)[0] + ".json"
            snap = PolicySnapshot.load_json(js) if os.path.isfile(js) else load_onnx_snapshot(src)
        if snap is None:
            return None
        dlg = CppGuideDialog(self, snap, self.cfg, folder, note=note)
        dlg.show()
        self._cpp_guide_dlg = dlg          # keep a reference (non-modal)
        return dlg

    def export_csv(self):
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export telemetry", f"bb8_telemetry_{timestamp()}.csv",
                                                       "CSV (*.csv)")
        if not dst:
            return
        self.recorder.to_csv(dst)
        tp = os.path.splitext(dst)[0] + "_training_curves.csv"
        self.train_plots.to_csv(tp)
        src = os.path.join(self.trainer.session_dir or "", "training_progress.csv")
        if self.trainer.session_dir and os.path.isfile(src):
            shutil.copy2(src, os.path.splitext(dst)[0] + "_training_progress.csv")
        self.log(f"Telemetry exported -> {dst} (+ training curves)")

    def export_bundle(self):
        snap = self._current_snapshot()
        if snap is None:
            return
        out = QtWidgets.QFileDialog.getExistingDirectory(self, "Bundle output folder",
                                                         os.path.join(os.path.abspath(self.cfg.workspace_dir), "exports"))
        if not out:
            return
        tmp = tempfile.mkdtemp(prefix="bb8_bundle_")
        onnx_p = export_onnx(snap, os.path.join(tmp, "bb8_policy.onnx"))
        cpp = generate_cpp(snap, tmp)
        cpp.update(write_cpp_guide(snap, tmp, self.cfg))
        tel = self.recorder.to_csv(os.path.join(tmp, "telemetry.csv"))
        curves = os.path.join(tmp, "training_curves.csv")
        self.train_plots.to_csv(curves)
        xml_p = os.path.join(tmp, "bb8_model.xml")
        with open(xml_p, "w") as f:
            f.write(getattr(self.sim, "xml", ""))
        prog = os.path.join(self.trainer.session_dir or "", "training_progress.csv")
        files = {"policy/bb8_policy.onnx": onnx_p, "policy/bb8_policy.json": snap.save_json(os.path.join(tmp, "p.json")),
                 "cpp/bb8_policy_inference.cpp": cpp["cpp"], "cpp/bb8_policy_inference.h": cpp["h"],
                 "cpp/IMPLEMENTATION_GUIDE.md": cpp.get("guide"), "cpp/example_main.cpp": cpp.get("example"),
                 "cpp/io_diagram.svg": cpp.get("diagram"),
                 "telemetry/telemetry.csv": tel, "telemetry/training_curves.csv": curves,
                 "telemetry/training_progress.csv": prog if os.path.isfile(prog) else None,
                 "model/bb8_model.xml": xml_p}
        z = create_experiment_bundle(out, self.cfg, files, {"README.txt": (
            "BB-8 experiment bundle.\npolicy/: ONNX + JSON snapshot (load with onnxruntime on Jetson)\n"
            "cpp/: zero-dependency inference (compile with deployment_jetson/CMakeLists.txt)\n"
            "model/: exact MuJoCo MJCF used\ntelemetry/: time series + training curves\n"
            "config_snapshot.json: every randomisation & hyper-parameter\n")})
        shutil.rmtree(tmp, ignore_errors=True)
        self.log(f"Experiment bundle -> {z}")
        QtWidgets.QMessageBox.information(self, "Bundle exported", z)

    # ---------------------------------------------------- resources / ESC
    def _cpu_changed(self, txt):
        self.cfg.resources.cpu_percent = int(txt.rstrip("%"))
        self.log(f"CPU governor: {txt} -> {len(allowed_cores(self.cfg.resources.cpu_percent))} of "
                 f"{os.cpu_count()} cores (applies to the next training start)")

    def _resource_monitor(self):
        if psutil is None:
            return
        vm = psutil.virtual_memory()
        rss = process_tree_rss_mb()
        cores = len(allowed_cores(self.cfg.resources.cpu_percent))
        self.res_label.setText(f"  RAM {vm.percent:.0f}% (app {rss:,.0f} MB) | CPU {psutil.cpu_percent():.0f}% | "
                               f"cores {cores}/{os.cpu_count()}  ")
        if vm.percent > self.cfg.resources.ram_ceiling_percent:
            self.res_label.setStyleSheet(f"color: {THEMES[self.cfg.viewer.theme]['danger']}; font-weight: 700;")
            if self.trainer.running and not getattr(self, "_ram_alarm", False):
                self.trainer.send(cmd="save")
                self.log(f"RAM {vm.percent:.0f}% exceeds ceiling -> checkpoint requested")
                self._ram_alarm = True
        else:
            self.res_label.setStyleSheet("")
            self._ram_alarm = False

    def _close_bench_link(self):
        """Stop the bench motor and release the serial port."""
        if self.bench_link is not None:
            try:
                self.bench_link.close()       # sends STOP first
            except Exception:
                pass
            self.bench_link = None
            self.log("Bench motor stopped, serial port released")

    def emergency_reset(self):
        """ESC: halt everything immediately, then optionally restore factory defaults."""
        self.robot_panel.estop()             # real robot first
        self.timer.stop()
        self.sim_running = False
        self._close_bench_link()
        self.trainer.kill()
        self._banner_finished("Training killed", "Reset & Kill Workers stopped it. The last saved checkpoint is kept.")
        self._release_local_grid()
        self.grid.release()
        self.viewport.release()
        self._update_train_buttons()
        self.train_lbl.setText("Killed")
        self.log("⛔ EMERGENCY STOP: simulation halted, training workers killed, queues flushed, renderers released")
        r = QtWidgets.QMessageBox.question(self, "Emergency stop",
                                           "All simulations and workers were stopped.\n\n"
                                           "Reset ALL simulation parameters to factory defaults?",
                                           QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                                           QtWidgets.QMessageBox.No)
        if r == QtWidgets.QMessageBox.Yes:
            theme, ws = self.cfg.viewer.theme, self.cfg.workspace_dir
            self.cfg = default_config()
            self.cfg.viewer.theme, self.cfg.workspace_dir = theme, ws
            self.resume_path = None
            self.loaded_session_dir = None
            self._rebuild_config_ui()
            self.log("All parameters reset to defaults")
        self.rebuild_sim()
        self.set_mode(self.cfg.viewer.mode)
        self.sim_running = True
        self.play_act.setText("❚❚ Pause sim")
        self.tl_play.setText("❚❚")
        self._last_tick = time.perf_counter()
        self.timer.start()

    def _rebuild_config_ui(self):
        idx = self.cfg_tabs.currentIndex()
        old = self.left_dock.widget()
        self._build_config_tabs()
        if old is not None:
            old.deleteLater()
        self.cfg_tabs.setCurrentIndex(idx)
        if getattr(self, "_training_highlight", False):
            self.set_training_highlight(True)
        self.model_combo.setCurrentIndex(MODEL_INDEX.get(self.cfg.model_type, 1))
        self.cpu_combo.setCurrentText(f"{self.cfg.resources.cpu_percent}%")
        self.ram_spin.setValue(self.cfg.resources.ram_ceiling_percent)
        self.grid_count.setValue(self.cfg.viewer.grid_count)

    # ---------------------------------------------------------------- misc
    def apply_theme(self, theme: str):
        self.cfg.viewer.theme = theme
        QtWidgets.QApplication.instance().setStyleSheet(make_stylesheet(theme))
        pg.setConfigOption("foreground", THEMES[theme]["plot_fg"])
        pg.setConfigOption("background", THEMES[theme]["plot_bg"])      # plots created later (bench, robot tab)
        self.telemetry.apply_theme(theme)
        self.train_plots.apply_theme(theme)
        self._theme_all_plots(theme)
        self.theme_btn.setText("Dark theme" if theme == "light" else "Light theme")
        self.theme_btn.setChecked(theme == "light")

    def _theme_all_plots(self, theme: str) -> None:
        """Every pyqtgraph view in the window (bench, robot tab, wizard...) follows the theme, not only the docks."""
        t = THEMES[theme]
        for gv in self.findChildren(pg.GraphicsView):
            gv.setBackground(t["plot_bg"])
            for item in gv.scene().items():
                if isinstance(item, pg.AxisItem):
                    item.setPen(t["plot_fg"])
                    item.setTextPen(t["plot_fg"])
                elif isinstance(item, pg.LegendItem):
                    item.setBrush(pg.mkBrush(t["plot_bg"] + "d0"))
                    item.setLabelTextColor(t["plot_fg"])

    # ------------------------------------------------------------- real robot mirror
    def begin_robot_mirror(self):
        """Live robot data replaces the simulation in the 3D view and the telemetry plots during a robot run."""
        if self.sim_running:
            self.toggle_sim()
        self._mirror = {"t_plot": 0.0, "t_render": 0.0}
        self._mirror_dirty = True
        self.recorder.clear()
        self.telemetry.clear()
        self.statusBar().showMessage("Showing the REAL robot (simulation paused)", 5000)

    def end_robot_mirror(self):
        if getattr(self, "_mirror", None):
            self.telemetry.refresh(self.recorder.arrays(), live=False)
        self._mirror = None

    def mirror_robot(self, tels: List[dict]):
        if not getattr(self, "_mirror", None):
            self.begin_robot_mirror()
        s = self.sim
        pose_ok = isinstance(s, BB8BalanceEnv) and not s.roller_mode and hasattr(s, "hb_qadr")
        for d in tels:
            r, p, y = (math.radians(v) for v in d.get("rpy_deg", [0, 0, 0]))
            cmd, enc, gyro = d.get("cmd", [0, 0, 0]), d.get("enc_v", [0, 0, 0]), d.get("gyro", [0, 0, 0])
            tilt = d.get("tilt_deg", math.degrees(math.acos(max(-1.0, min(1.0, math.cos(r) * math.cos(p))))))
            vals = {"tilt_deg": tilt, "roll_deg": math.degrees(r), "pitch_deg": math.degrees(p),
                    "yaw_deg": math.degrees(y), "gx": gyro[0], "gy": gyro[1], "gz": gyro[2],
                    "cmd1": cmd[0], "cmd2": cmd[1], "cmd3": cmd[2], "enc1": enc[0], "enc2": enc[1], "enc3": enc[2]}
            if pose_ok:
                q = rpy_to_quat(r, p, y)
                s.data.qpos[s.hb_qadr:s.hb_qadr + 4] = q
                s.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
                if "odo" in d:
                    s.data.qpos[0:2] = d["odo"]
                mujoco.mj_kinematics(s.model, s.data)
            self.recorder.add(d.get("t", 0.0), s.data.qpos, s.data.mocap_pos, vals)
        now = time.time()
        m = self._mirror
        if pose_ok and now - m["t_render"] > 0.04:
            m["t_render"] = now
            self.viewport.overlay = f"REAL ROBOT  t={tels[-1].get('t', 0):.1f}s  tilt={vals['tilt_deg']:.1f}°"
            self.viewport.render_now()
        if now - m["t_plot"] > 0.1:
            m["t_plot"] = now
            self.telemetry.refresh(self.recorder.arrays(), live=True)

    def open_setup_wizard(self, session_path: Optional[str] = None):
        from setup_wizard import SetupTrainingWizard, WizardSession
        if session_path and os.path.isfile(session_path):
            sess = WizardSession.load(session_path)
            self._setup_wizard = SetupTrainingWizard(self, session=sess, session_path=session_path)
        elif getattr(self, "_setup_wizard", None) is None:
            self._setup_wizard = SetupTrainingWizard(self)
        self._setup_wizard.show()
        self._setup_wizard.raise_()
        self._setup_wizard.activateWindow()

    def load_wizard_session_dialog(self):
        from setup_wizard import wizard_sessions_dir
        d = wizard_sessions_dir(self.cfg)
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Wizard Session", d, "BB-8 Wizard Session (*.bb8wizard.json *.json)"
        )
        if p:
            self.open_setup_wizard(session_path=p)

    def apply_robustness_tier(self, tier: str, ask: bool = True):
        if ask and QtWidgets.QMessageBox.question(
                self, "Apply robustness preset",
                f"Replace all randomisation, terrain and push settings with the '{tier}' preset?\n"
                f"Robot geometry (incl. the head CoM offset) is kept. Undo: File -> Open the last saved preset.") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.cfg = apply_robustness_preset(self.cfg, tier)
        self._rebuild_config_ui()
        self.rebuild_sim()
        self.update_viewport_badges()
        self.log(f"Applied robustness preset: {tier}")

    def open_bringup_wizard(self):
        from bringup_wizard import BringupWizard
        if getattr(self, "_wizard", None) is None:
            self._wizard = BringupWizard(self)
        self._wizard.show()
        self._wizard.raise_()

    def set_software_rendering(self, on: bool, ask: bool = True) -> bool:
        """Remember the rendering mode and restart the app so mujoco picks the new OpenGL backend."""
        render_setup.set_software_preference(on)
        if hasattr(self, "software_action"):
            self.software_action.blockSignals(True)
            self.software_action.setChecked(on)
            self.software_action.blockSignals(False)
        what = "software (CPU) rendering" if on else "normal (graphics card) rendering"
        if ask and QtWidgets.QMessageBox.question(
                self, "Restart needed", f"Switch to {what}? The app restarts; your settings are kept.") \
                != QtWidgets.QMessageBox.Yes:
            self.log(f"Rendering preference: {what} (applies at the next start)")
            return False
        self.log(f"Restarting with {what}")
        if render_setup.restart_app():
            QTimer.singleShot(0, self.close)
            return True
        self.error(RuntimeError("could not start a new instance of the app"), "restarting")
        return False

    def error(self, err, context: str = ""):
        """Plain-language error dialog; the full technical error goes to the Log tab."""
        return show_error(self, err, context, self.log)

    def log(self, text: str):
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        if hasattr(self, "log_box"):
            self.log_box.appendPlainText(line)
        print(line, flush=True)

    def closeEvent(self, ev):
        if not self.maybe_save_changes("close the app"):
            ev.ignore()
            return
        try:
            self.robot_panel.shutdown()
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("state", self.saveState())
        except Exception:
            pass
        self.timer.stop()
        if self.trainer.running:
            r = QtWidgets.QMessageBox.question(self, "Quit", "Training is running. Save a checkpoint and stop it?",
                                               QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if r == QtWidgets.QMessageBox.Yes:
                self.trainer.stop()
                t0 = time.time()
                while self.trainer.running and time.time() - t0 < 15:
                    QtWidgets.QApplication.processEvents()
                    time.sleep(0.05)
        self._close_bench_link()
        self.trainer.kill()
        self._release_local_grid()
        self.grid.release()
        self.viewport.release()
        super().closeEvent(ev)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--config", help="open a project (.bb8proj) or configuration JSON")
    ap.add_argument("--workspace", help="workspace directory (default ./workspace)")
    ap.add_argument("--mode", choices=["single", "grid", "headless", "console"])
    ap.add_argument("--screenshot", help="render the window to PNG after N seconds and quit (CI / docs)")
    ap.add_argument("--screenshot-delay", type=float, default=3.0)
    ap.add_argument("--fresh", action="store_true", help="(kept for old shortcuts) the app always starts from "
                                                       "factory defaults unless a project is opened")
    ap.add_argument("--software-gl", action="store_true", help="draw the 3D view with software OpenGL (CPU)")
    ap.add_argument("--hardware-gl", action="store_true", help="ignore a remembered software-rendering setting")
    ap.add_argument("--no-start-window", action="store_true", help="open straight into the main window")
    ap.add_argument("--self-test", action="store_true",
                    help="headless check of physics, ONNX/C++ export and a short multi-process training run")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test(args.workspace)
    # settings live in project files, never in this PC's registry: start from factory defaults (or --config)
    cfg = load_project(args.config)[0] if args.config else default_config()
    if args.workspace:
        cfg.workspace_dir = args.workspace
    elif getattr(sys, "frozen", False):  # packaged .exe: keep the workspace next to the executable
        cfg.workspace_dir = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "workspace")
    if args.mode:
        cfg.viewer.mode = args.mode
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    pg.setConfigOptions(antialias=True)
    win = MainWindow(cfg)
    install_excepthook(lambda: win, win.log)
    win.show()
    if not args.screenshot and not args.no_start_window and \
            str(win.settings.value("start/show", "true")) == "true":
        QTimer.singleShot(150, win.show_start_window)
    if args.screenshot:
        def snap():
            win.grab().save(args.screenshot)
            win.close()
            app.quit()
        QTimer.singleShot(int(args.screenshot_delay * 1000), snap)
    ret = app.exec()
    shutdown_qt(app, win)
    return ret


def self_test(workspace: Optional[str] = None) -> int:
    """`python main_gui.py --self-test`: physics, exports and a short multi-process training run."""
    ws = workspace or os.path.join(tempfile.gettempdir(), f"bb8_selftest_{os.getpid()}")
    cfg = default_config()
    cfg.workspace_dir = ws
    t0 = time.time()
    try:
        env = BB8BalanceEnv(cfg)
        env.reset(seed=0)
        for _ in range(50):
            env.step(env.action_space.sample())
        print(f"[1/3] physics OK ({cfg.robot.ball_radius_m * 200:.0f} cm ball)", flush=True)
        ensure_initial_policy(cfg)
        generate_cpp(PolicySnapshot.load_json(os.path.join(ws, "initial_policy.json")), os.path.join(ws, "exports"))
        from plugins import discover_plugins
        from rl_onnx_cpp_engine import evaluate_policy
        ev = evaluate_policy(controller_from_config(cfg), cfg, episodes=1, difficulty=1.0, max_seconds=5)
        if ev["falls"]:
            raise RuntimeError(f"classical controller fell: {ev}")
        n_plugins = len(discover_plugins(cfg))
        import stepper_bench as SB
        sb = SB.analyze(SB.simulate(cfg), cfg)
        if abs(sb["speed_ratio"] - 1.0) > 0.02 or sb["lost_sync"]:
            raise RuntimeError(f"stepper bench simulation failed: {sb}")
        build_jetson_package(cfg, os.path.join(ws, "exports"), os.path.join(ws, "initial_policy.onnx"))
        import bench_rl_env
        bc = cfg.copy()
        bc.model_type = "stepper_bench"
        ev_b = bench_rl_env.evaluate(bench_rl_env.RampController(bc), bc, episodes=1)
        if ev_b["falls"]:
            raise RuntimeError(f"stepper bench RL baseline stalled: {ev_b}")
        bench_rl_env.build_diy_kit(bc, os.path.join(ws, "exports"))
        print(f"[2/3] ONNX + C++ export, classical controller, {n_plugins} plugins, Jetson package, bench RL kit OK",
              flush=True)
        tc = cfg.training
        tc.n_envs, tc.vec_env, tc.n_steps, tc.batch_size, tc.n_epochs = 2, "subproc", 256, 128, 1
        tc.total_timesteps, tc.best_window_episodes = 1024, 2
        tc.bc_samples, tc.bc_epochs, tc.bc_dagger_rounds, tc.value_warmup_epochs = 3000, 2, 1, 1   # tiny warm start
        tc.eval_episodes, tc.eval_seconds = 1, 3.0
        cfg.viewer.mode = "headless"
        ctl = TrainingController()
        ctl.start(cfg)
        msgs = []
        while time.time() - t0 < 600:
            msgs += ctl.poll()
            if any(m["type"] == "finished" for m in msgs):
                break
            time.sleep(0.2)
        ctl.kill()
        errs = [m for m in msgs if m["type"] == "error"]
        if errs or not any(m["type"] == "episode" for m in msgs):
            print("[3/3] training FAILED:\n" + (errs[0]["trace"] if errs else "no episodes / timeout"), flush=True)
            return 1
        if not any(m["type"] == "warm_start" for m in msgs):
            print("[3/3] warm start did not run", flush=True)
            return 1
        print(f"[3/3] warm start + multi-process training OK ({sum(m['type'] == 'episode' for m in msgs)} episodes)",
              flush=True)
        print(f"SELF-TEST PASSED in {time.time() - t0:.0f} s  (workspace {ws})", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


def shutdown_qt(app, win) -> None:
    """Destroy widgets while the interpreter is alive (avoids pyqtgraph/PySide atexit teardown errors)."""
    win.deleteLater()
    app.processEvents()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    app.processEvents()


if __name__ == "__main__":
    sys.exit(main())
