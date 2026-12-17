"""
start_window.py
===============

Start window shown when the app opens (like the welcome screen of a CAD program): start something new on the
left, or pick up a saved session from a file-manager view on the right.

* ``scan_sessions``  finds training sessions (``<workspace>/sessions/*``, the stepper-bench workspace and any
  folders you add), wizard sessions (``*.bb8wizard.json``) and recent configuration presets, and reads what is
  needed to show them: progress, episodes, recent survival, model, thumbnail. Pure Python (testable).
* ``StartWindow``    the dialog. ``choice`` holds what was picked: ``("new" | "wizard" | "bench" | "preset" |
  "open_preset_dialog" | "open_folder_dialog" | "session" | "resume" | "wizard_session", path or None)``.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import os
import shutil
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

THUMB_FILE = "thumbnail.png"
THUMB_SIZE = QtCore.QSize(152, 95)
KIND_LABEL = {"project": "Project", "session": "Training session", "bench_session": "Stepper bench session",
              "wizard": "Wizard session", "preset": "Configuration preset"}


# ----------------------------------------------------------------------------------------------- scanning
@dataclass
class SessionInfo:
    path: str
    kind: str                                  # session | bench_session | wizard | preset
    name: str
    modified: float
    steps: int = 0
    total: int = 0
    episodes: int = 0
    recent_survival_s: Optional[float] = None
    recent_falls_pct: Optional[float] = None
    has_best: bool = False
    has_latest: bool = False
    model: str = ""
    details: dict = field(default_factory=dict)
    thumbnail: Optional[str] = None

    @property
    def progress(self) -> float:
        return min(1.0, self.steps / self.total) if self.total else 0.0

    @property
    def status(self) -> str:
        if self.kind == "project" and "Trained model" in self.details:
            return "✔ trained model" if (self.has_best or self.has_latest) else "not trained yet"
        if self.kind not in ("session", "bench_session"):
            return ""
        if not self.steps:
            return "not started" if not self.has_latest else "warm start only"
        if self.progress >= 0.98:
            return "finished"
        return f"stopped at {self.progress * 100:.0f} %"

    @property
    def modified_text(self) -> str:
        return _dt.datetime.fromtimestamp(self.modified).strftime("%d %b %Y  %H:%M")


def _tail_rows(path: str, n: int = 60) -> Tuple[List[str], List[List[str]], int]:
    """Header, the last ``n`` rows and the number of data rows of a CSV, without reading it into memory twice."""
    try:
        with open(path, "rb") as f:
            header = f.readline().decode("utf-8", "replace").strip().split(",")
            count = 0
            for chunk in iter(lambda: f.read(1 << 20), b""):
                count += chunk.count(b"\n")
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - 64 * 1024))
            tail = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return [], [], 0
    rows = [r for r in csv.reader(io.StringIO("\n".join(tail[-n:]))) if len(r) == len(header)]
    return header, rows, count


def _friendly_name(path: str) -> str:
    """session_20261201_160000 -> 'Session 1 Dec 2026, 16:00' (other folder names stay as they are)."""
    base = os.path.basename(path.rstrip("/\\"))
    try:
        t = _dt.datetime.strptime(base.replace("session_", ""), "%Y%m%d_%H%M%S")
        return f"Session {t.day} {t:%b %Y}, {t:%H:%M}"
    except ValueError:
        return base


def read_training_session(path: str, kind: str = "session") -> Optional[SessionInfo]:
    cfg_p = os.path.join(path, "config.json")
    if not os.path.isfile(cfg_p):
        return None
    try:
        cfg = json.load(open(cfg_p))
    except (OSError, ValueError):
        return None
    meta = {}
    sp = os.path.join(path, "session.json")
    if os.path.isfile(sp):
        try:
            meta = json.load(open(sp))
        except (OSError, ValueError):
            meta = {}
    mtimes = [os.path.getmtime(os.path.join(path, f)) for f in os.listdir(path)
              if os.path.isfile(os.path.join(path, f))]
    info = SessionInfo(path=path, kind=kind, name=meta.get("name") or _friendly_name(path),
                       modified=max(mtimes) if mtimes else os.path.getmtime(path))
    tr = cfg.get("training", {})
    info.total = int(tr.get("total_timesteps", 0))
    info.has_best = os.path.isfile(os.path.join(path, "best_model.zip"))
    info.has_latest = os.path.isfile(os.path.join(path, "latest_model.zip"))
    rb = cfg.get("robot", {})
    bench = cfg.get("model_type") == "stepper_bench"
    if bench:
        info.kind = "bench_session"
        info.model = f"Stepper bench, {cfg.get('bench_rl', {}).get('task', '')} task"
    elif cfg.get("model_type") == "head_board":
        task = cfg.get("head_board", {}).get("task", "hold")
        info.model = "Head on tilting board, " + ("drive uphill" if task == "climb" else "stay at start")
    else:
        info.model = (f"BB-8, ball Ø {rb.get('ball_radius_m', 0) * 200:.0f} cm, zenith {rb.get('zenith_angle_deg', 0):g}°")
    net = cfg.get("network", {})
    info.details = {"Algorithm": tr.get("algorithm", ""), "Network": "-".join(str(x) for x in net.get("hidden_layers", [])),
                    "Parallel envs": tr.get("n_envs", ""),
                    "Uncertainty": (f"±{cfg.get('uncertainty', {}).get('percent', 0):g} %"
                                    if cfg.get("uncertainty", {}).get("percent", 0) else "off")}
    if meta.get("saved"):
        info.details["Saved"] = meta["saved"]
    if meta.get("project_name"):
        info.details["Project"] = meta["project_name"]
    header, rows, count = _tail_rows(os.path.join(path, "training_progress.csv"))
    if rows:
        col = {k: i for i, k in enumerate(header)}
        info.episodes = count
        try:
            info.steps = int(float(rows[-1][col["timesteps"]]))
            surv = [float(r[col["survival_s"]]) for r in rows]
            info.recent_survival_s = sum(surv) / len(surv)
            if "fallen" in col:
                falls = [r[col["fallen"]] in ("1", "True", "true", "1.0") for r in rows]
                info.recent_falls_pct = 100.0 * sum(falls) / len(falls)
        except (KeyError, ValueError):
            pass
    th = os.path.join(path, THUMB_FILE)
    info.thumbnail = th if os.path.isfile(th) else None
    return info


def read_wizard_session(path: str) -> Optional[SessionInfo]:
    try:
        d = json.load(open(path))
    except (OSError, ValueError):
        return None
    name = d.get("name") or os.path.basename(path).replace(".bb8wizard.json", "")
    info = SessionInfo(path=path, kind="wizard", name=name, modified=os.path.getmtime(path))
    done = len(d.get("completed_steps", []))
    info.model = f"Mission {d.get('mission', '?')}, {d.get('robustness_tier', '?')} robustness"
    info.details = {"Steps done": f"{done} / 8", "Notes": (d.get("notes") or "")[:120]}
    return info


def read_project(path: str, workspace: Optional[str] = None) -> Optional[SessionInfo]:
    """A .bb8proj project file (robot + training setup), and whether a network was trained with it."""
    if not os.path.isfile(path):
        return None
    from project import project_summary
    sm = project_summary(path)
    if not sm:
        return None
    info = SessionInfo(path=path, kind="project", name=sm.get("name") or os.path.basename(path),
                       modified=os.path.getmtime(path), model=sm.get("model", ""),
                       thumbnail=path + ".png" if os.path.isfile(path + ".png") else None)
    info.details = {"Training steps": f"{sm.get('steps', 0):,}",
                    "Uncertainty": f"±{sm['uncertainty']:g} %" if sm.get("uncertainty") else "off",
                    "Notes": (sm.get("notes") or "")[:120]}
    if workspace:
        from model_status import project_models
        ms = project_models(workspace, path, sm.get("model_type"))
        if ms:
            m = ms[0]
            info.has_best = bool(m.onnx)
            info.has_latest = m.resume is not None
            info.steps, info.total, info.recent_survival_s = m.steps, m.total, m.survival_s
            info.details = {"Trained model": f"YES - {m.summary()} ({m.when})", **info.details}
        else:
            info.details = {"Trained model": "not trained yet", **info.details}
    return info


def read_preset(path: str, workspace: Optional[str] = None) -> Optional[SessionInfo]:
    if not os.path.isfile(path):
        return None
    if path.endswith(".bb8proj"):
        return read_project(path, workspace)
    info = SessionInfo(path=path, kind="preset", name=os.path.basename(path), modified=os.path.getmtime(path))
    try:
        cfg = json.load(open(path))
        rb = cfg.get("robot", {})
        info.model = f"ball Ø {rb.get('ball_radius_m', 0) * 200:.0f} cm, zenith {rb.get('zenith_angle_deg', 0):g}°"
    except (OSError, ValueError):
        pass
    return info


def scan_sessions(workspace: str, extra_folders: Sequence[str] = (), presets: Sequence[str] = ()) -> List[SessionInfo]:
    """All sessions the start window can show, newest first."""
    out: List[SessionInfo] = []
    seen = set()
    roots = [os.path.join(workspace, "sessions"), os.path.join(workspace, "stepper_bench_rl", "sessions"),
             os.path.join(workspace, "head_board_rl", "sessions")]
    roots += list(extra_folders)
    for root in roots:
        if not os.path.isdir(root):
            continue
        cands = [root] + [os.path.join(root, d) for d in os.listdir(root)]
        for p in cands:
            ap = os.path.abspath(p)
            if ap in seen or not os.path.isdir(p):
                continue
            s = read_training_session(p)
            if s:
                seen.add(ap)
                out.append(s)
    for root in [os.path.join(workspace, "wizard_sessions")] + list(extra_folders):
        if not os.path.isdir(root):
            continue
        for f in os.listdir(root):
            if f.endswith(".bb8wizard.json") and not f.startswith("_autosave"):
                s = read_wizard_session(os.path.join(root, f))
                if s:
                    out.append(s)
    pdir = os.path.join(workspace, "projects")
    proj = [os.path.join(pdir, f) for f in sorted(os.listdir(pdir)) if f.endswith(".bb8proj")] \
        if os.path.isdir(pdir) else []
    for p in list(proj) + list(presets):
        if os.path.abspath(p) in seen:
            continue
        s = read_preset(p, workspace)
        if s and os.path.abspath(p) not in seen:
            seen.add(os.path.abspath(p))
            out.append(s)
    out.sort(key=lambda s: s.modified, reverse=True)
    return out


def rename_session(info: SessionInfo, new_name: str) -> None:
    """Display name of a training session (stored in session.json; the folder keeps its name)."""
    sp = os.path.join(info.path, "session.json")
    meta = {}
    if os.path.isfile(sp):
        try:
            meta = json.load(open(sp))
        except (OSError, ValueError):
            meta = {}
    meta["name"] = new_name
    with open(sp, "w") as f:
        json.dump(meta, f, indent=2)
    info.name = new_name


# ----------------------------------------------------------------------------------------------- dialog
def placeholder_thumbnail(kind: str, size: QtCore.QSize = THUMB_SIZE, dark: bool = True) -> QtGui.QPixmap:
    """Simple drawn picture for sessions without a saved screenshot: ball + head, or a document."""
    pm = QtGui.QPixmap(size)
    pm.fill(QtGui.QColor("#1b212b" if dark else "#e6eaf0"))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    w, h = size.width(), size.height()
    ink = QtGui.QColor("#8b97ab" if dark else "#5a667a")
    if kind in ("session", "bench_session"):
        if kind == "bench_session":                      # motor block + shaft
            p.setPen(QtGui.QPen(ink, 2))
            p.setBrush(QtGui.QColor("#2a3240" if dark else "#d3d9e2"))
            p.drawRoundedRect(QtCore.QRectF(w * 0.30, h * 0.30, w * 0.28, h * 0.42), 4, 4)
            p.drawLine(QtCore.QPointF(w * 0.58, h * 0.51), QtCore.QPointF(w * 0.74, h * 0.51))
            p.setBrush(QtGui.QColor("#ff8a1f"))
            p.drawEllipse(QtCore.QPointF(w * 0.76, h * 0.51), h * 0.08, h * 0.08)
        else:                                            # ball + head
            r = h * 0.30
            c = QtCore.QPointF(w / 2, h * 0.62)
            p.setPen(QtGui.QPen(ink, 1.5))
            p.setBrush(QtGui.QColor("#eef1f5"))
            p.drawEllipse(c, r, r)
            p.setBrush(QtGui.QColor("#ff8a1f"))
            p.drawEllipse(c + QtCore.QPointF(-r * 0.25, r * 0.05), r * 0.32, r * 0.32)
            p.setBrush(QtGui.QColor("#eef1f5"))
            p.drawChord(QtCore.QRectF(c.x() - r * 0.62, c.y() - r * 1.55, r * 1.24, r * 1.1), 0, 180 * 16)
    else:                                                # document
        p.setPen(QtGui.QPen(ink, 1.5))
        p.setBrush(QtGui.QColor("#2a3240" if dark else "#f7f9fb"))
        p.drawRect(QtCore.QRectF(w * 0.38, h * 0.18, w * 0.24, h * 0.64))
        for k in range(4):
            y = h * (0.32 + 0.11 * k)
            p.drawLine(QtCore.QPointF(w * 0.42, y), QtCore.QPointF(w * 0.58, y))
    p.end()
    return pm


class _Tile(QtWidgets.QFrame):
    """Big 'New ...' entry on the left: title + one line of explanation."""
    clicked = QtCore.Signal()

    def __init__(self, title: str, subtitle: str, primary: bool = False):
        super().__init__()
        self.setObjectName("tilePrimary" if primary else "tile")
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover)
        self.setFocusPolicy(Qt.StrongFocus)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 9, 12, 9)
        v.setSpacing(2)
        t = QtWidgets.QLabel(title)
        t.setObjectName("tileTitle")
        s = QtWidgets.QLabel(subtitle)
        s.setObjectName("muted")
        s.setWordWrap(True)
        v.addWidget(t)
        v.addWidget(s)
        self.title = title

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
        else:
            super().keyPressEvent(e)


class StartWindow(QtWidgets.QDialog):
    PLACES = [("recent", "Recent"), ("project", "Projects"), ("session", "Training sessions"), ("bench_session", "Stepper bench sessions"),
              ("wizard", "Wizard sessions"), ("preset", "Configuration presets")]

    def __init__(self, parent, workspace: str, settings: QtCore.QSettings, app_name: str = "", version: str = "",
                 dark: bool = True):
        super().__init__(parent)
        self.setWindowTitle(f"{app_name} - start" if app_name else "Start")
        self.setObjectName("startWindow")
        self.workspace = os.path.abspath(workspace)
        self.settings = settings
        self.dark = dark
        self.choice: Tuple[Optional[str], Optional[str]] = (None, None)
        self.items: List[SessionInfo] = []
        self._thumbs = {}
        self.resize(1240, 740)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        head = QtWidgets.QHBoxLayout()
        ttl = QtWidgets.QLabel(app_name or "BB-8 RL Studio")
        ttl.setObjectName("h1")
        head.addWidget(ttl)
        ver = QtWidgets.QLabel(f"v{version}" if version else "")
        ver.setObjectName("muted")
        head.addWidget(ver)
        head.addStretch(1)
        wsl = QtWidgets.QLabel(f"Workspace: {self.workspace}")
        wsl.setObjectName("muted")
        head.addWidget(wsl)
        root.addLayout(head)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        # ---- left: new
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(8)
        lbl = QtWidgets.QLabel("New")
        lbl.setObjectName("h2")
        left.addWidget(lbl)
        for key, title, sub, prim in (
                ("new", "New BB-8 model", "Factory defaults: 50 cm ball, three omniwheels, classical controller "
                                          "driving the view.", True),
                ("wizard", "Training setup wizard", "Step by step: robot, head, robustness, training and export.",
                 False),
                ("bench", "Stepper bench", "One motor and encoder on the bench: tests and motor-control training.",
                 False)):
            t = _Tile(title, sub, prim)
            t.clicked.connect(lambda k=key: self._finish(k, None))
            left.addWidget(t)
        lbl = QtWidgets.QLabel("Open")
        lbl.setObjectName("h2")
        left.addSpacing(6)
        left.addWidget(lbl)
        for key, title, sub in (("open_preset_dialog", "Project file…", "A .bb8proj project (or an older .json "
                                                                         "preset)."),
                                ("open_folder_dialog", "Session folder…", "A training session saved anywhere.")):
            t = _Tile(title, sub)
            t.clicked.connect(lambda k=key: self._finish(k, None))
            left.addWidget(t)
        left.addStretch(1)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(270)
        body.addWidget(lw)

        # ---- right: file manager
        fm = QtWidgets.QVBoxLayout()
        fm.setSpacing(6)
        lbl = QtWidgets.QLabel("Saved sessions")
        lbl.setObjectName("h2")
        fm.addWidget(lbl)
        bar = QtWidgets.QHBoxLayout()
        self.path_lbl = QtWidgets.QLabel()
        self.path_lbl.setObjectName("muted")
        bar.addWidget(self.path_lbl, 1)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search name, model, status…")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(240)
        self.search.textChanged.connect(self._fill)
        bar.addWidget(self.search)
        self.btn_icons = QtWidgets.QToolButton(text="Icons", checkable=True)
        self.btn_details = QtWidgets.QToolButton(text="Details", checkable=True)
        grp = QtWidgets.QButtonGroup(self)
        for b in (self.btn_icons, self.btn_details):
            grp.addButton(b)
            bar.addWidget(b)
        self.btn_icons.toggled.connect(lambda on: on and self._set_view("icons"))
        self.btn_details.toggled.connect(lambda on: on and self._set_view("details"))
        ref = QtWidgets.QToolButton(text="Refresh")
        ref.clicked.connect(self.refresh)
        bar.addWidget(ref)
        fm.addLayout(bar)

        split = QtWidgets.QHBoxLayout()
        split.setSpacing(8)
        self.places = QtWidgets.QListWidget()
        self.places.setObjectName("places")
        self.places.setFixedWidth(190)
        for key, text in self.PLACES:
            it = QtWidgets.QListWidgetItem(text)
            it.setData(Qt.UserRole, key)
            self.places.addItem(it)
        for folder in self._extra_folders():
            it = QtWidgets.QListWidgetItem(os.path.basename(folder.rstrip("/\\")) or folder)
            it.setData(Qt.UserRole, "folder:" + folder)
            it.setToolTip(folder)
            self.places.addItem(it)
        add = QtWidgets.QPushButton("Add folder…")
        add.clicked.connect(self._add_folder)
        pl = QtWidgets.QVBoxLayout()
        pl.addWidget(self.places, 1)
        pl.addWidget(add)
        split.addLayout(pl)
        self.places.currentRowChanged.connect(lambda _r: self._fill())

        self.stack = QtWidgets.QStackedWidget()
        self.icons = QtWidgets.QListWidget()
        self.icons.setViewMode(QtWidgets.QListView.IconMode)
        self.icons.setIconSize(THUMB_SIZE)
        self.icons.setResizeMode(QtWidgets.QListView.Adjust)
        self.icons.setMovement(QtWidgets.QListView.Static)
        self.icons.setGridSize(QtCore.QSize(THUMB_SIZE.width() + 24, THUMB_SIZE.height() + 58))
        self.icons.setSpacing(6)
        self.icons.setWordWrap(True)
        self.icons.setUniformItemSizes(True)
        self.icons.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.details_view = QtWidgets.QTreeWidget()
        self.details_view.setRootIsDecorated(False)
        self.details_view.setAlternatingRowColors(True)
        self.details_view.setSortingEnabled(True)
        self.details_view.setHeaderLabels(["Name", "Type", "Modified", "Progress", "Steps", "Episodes",
                                           "Recent survival", "Model"])
        for w_ in (self.icons, self.details_view):
            w_.setContextMenuPolicy(Qt.CustomContextMenu)
            w_.customContextMenuRequested.connect(self._context_menu)
        self.icons.itemSelectionChanged.connect(self._selection_changed)
        self.details_view.itemSelectionChanged.connect(self._selection_changed)
        self.icons.itemDoubleClicked.connect(lambda _it: self.open_selected())
        self.details_view.itemDoubleClicked.connect(lambda _it, _c: self.open_selected())
        self.empty_lbl = QtWidgets.QLabel()
        self.empty_lbl.setObjectName("muted")
        self.empty_lbl.setAlignment(Qt.AlignCenter)
        self.empty_lbl.setWordWrap(True)
        self.stack.addWidget(self.icons)
        self.stack.addWidget(self.details_view)
        self.stack.addWidget(self.empty_lbl)
        split.addWidget(self.stack, 1)

        # preview pane
        pv = QtWidgets.QFrame()
        pv.setObjectName("card")
        pv.setFixedWidth(260)
        pvl = QtWidgets.QVBoxLayout(pv)
        self.pv_img = QtWidgets.QLabel()
        self.pv_img.setAlignment(Qt.AlignCenter)
        self.pv_img.setMinimumHeight(150)
        self.pv_name = QtWidgets.QLabel()
        self.pv_name.setObjectName("tileTitle")
        self.pv_name.setWordWrap(True)
        self.pv_bar = QtWidgets.QProgressBar()
        self.pv_bar.setRange(0, 1000)
        self.pv_bar.setTextVisible(True)
        self.pv_info = QtWidgets.QLabel()
        self.pv_info.setWordWrap(True)
        self.pv_info.setTextFormat(Qt.RichText)
        self.pv_info.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.btn_open = QtWidgets.QPushButton("Open")
        self.btn_open.setObjectName("accent")
        self.btn_open.clicked.connect(self.open_selected)
        self.btn_resume = QtWidgets.QPushButton("Open and continue training")
        self.btn_resume.setObjectName("important")
        self.btn_resume.clicked.connect(lambda: self.open_selected(resume=True))
        self.btn_folder = QtWidgets.QPushButton("Show in folder")
        self.btn_folder.clicked.connect(self._show_in_folder)
        for w_ in (self.pv_img, self.pv_name, self.pv_bar, self.pv_info):
            pvl.addWidget(w_)
        pvl.addStretch(1)
        for w_ in (self.btn_open, self.btn_resume, self.btn_folder):
            pvl.addWidget(w_)
        split.addWidget(pv)
        fm.addLayout(split, 1)
        body.addLayout(fm, 1)

        foot = QtWidgets.QHBoxLayout()
        self.chk_startup = QtWidgets.QCheckBox("Show this window when the app starts")
        self.chk_startup.setChecked(str(settings.value("start/show", "true")) == "true")
        self.chk_startup.toggled.connect(lambda on: settings.setValue("start/show", "true" if on else "false"))
        foot.addWidget(self.chk_startup)
        foot.addStretch(1)
        hint = QtWidgets.QLabel("File → Start window brings this back")
        hint.setObjectName("muted")
        foot.addWidget(hint)
        close = QtWidgets.QPushButton("Continue with the current model")
        close.clicked.connect(self.reject)
        foot.addWidget(close)
        root.addLayout(foot)

        QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_F2), self, activated=self._rename)
        QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Delete), self, activated=self._delete)
        view = str(settings.value("start/view", "icons"))
        (self.btn_details if view == "details" else self.btn_icons).setChecked(True)
        self.refresh()
        self.places.setCurrentRow(0)

    # ------------------------------------------------------------------ data
    def _extra_folders(self) -> List[str]:
        v = self.settings.value("start/folders") or []
        return [v] if isinstance(v, str) else [x for x in v if x]

    def refresh(self):
        presets = []
        for key in ("recent_projects", "recent_presets"):
            v = self.settings.value(key) or []
            presets += [v] if isinstance(v, str) else list(v)
        self.items = scan_sessions(self.workspace, self._extra_folders(), presets)
        self._fill()

    def _visible(self) -> List[SessionInfo]:
        it = self.places.currentItem()
        place = it.data(Qt.UserRole) if it else "recent"
        if place == "recent":
            items = self.items[:40]
        elif place.startswith("folder:"):
            root = os.path.abspath(place[7:])
            items = [s for s in self.items if os.path.abspath(s.path).startswith(root)]
        else:
            items = [s for s in self.items if s.kind == place]
        q = self.search.text().strip().lower()
        if q:
            items = [s for s in items if q in f"{s.name} {s.model} {s.status} {KIND_LABEL[s.kind]}".lower()]
        return items

    def _thumb(self, s: SessionInfo) -> QtGui.QIcon:
        key = (s.thumbnail or s.kind, self.dark)
        if key not in self._thumbs:
            pm = QtGui.QPixmap(s.thumbnail) if s.thumbnail else QtGui.QPixmap()
            if pm.isNull():
                pm = placeholder_thumbnail(s.kind, THUMB_SIZE, self.dark)
            else:
                pm = pm.scaled(THUMB_SIZE, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                x, y = (pm.width() - THUMB_SIZE.width()) // 2, (pm.height() - THUMB_SIZE.height()) // 2
                pm = pm.copy(x, y, THUMB_SIZE.width(), THUMB_SIZE.height())
            self._thumbs[key] = QtGui.QIcon(pm)
        return self._thumbs[key]

    def _fill(self, *_):
        it = self.places.currentItem()
        place = it.data(Qt.UserRole) if it else "recent"
        self.path_lbl.setText({"recent": "Recently used, newest first",
                               "session": os.path.join(self.workspace, "sessions"),
                               "bench_session": os.path.join(self.workspace, "stepper_bench_rl", "sessions"),
                               "wizard": os.path.join(self.workspace, "wizard_sessions"),
                               "preset": "Recently opened configuration files",
                               "project": os.path.join(self.workspace, "projects")
                               + "  (and recently opened projects)"}.get(place, place[7:]))
        items = self._visible()
        self.icons.clear()
        self.details_view.setSortingEnabled(False)
        self.details_view.clear()
        for s in items:
            sub = s.status or KIND_LABEL[s.kind]
            li = QtWidgets.QListWidgetItem(self._thumb(s), f"{s.name}\n{s.modified_text}\n{sub}")
            li.setData(Qt.UserRole, s)
            li.setToolTip(f"{KIND_LABEL[s.kind]}\n{s.path}")
            li.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            self.icons.addItem(li)
            row = [s.name, KIND_LABEL[s.kind], s.modified_text, s.status,
                   f"{s.steps:,}" if s.total else "", f"{s.episodes:,}" if s.episodes else "",
                   f"{s.recent_survival_s:.1f} s" if s.recent_survival_s is not None else "", s.model]
            ti = _SortItem(row)
            ti.setData(0, Qt.UserRole, s)
            ti.setData(2, Qt.UserRole + 1, s.modified)
            ti.setData(4, Qt.UserRole + 1, s.steps)
            ti.setData(5, Qt.UserRole + 1, s.episodes)
            ti.setData(6, Qt.UserRole + 1, s.recent_survival_s or 0.0)
            ti.setIcon(0, self._thumb(s))
            ti.setToolTip(0, s.path)
            self.details_view.addTopLevelItem(ti)
        self.details_view.setIconSize(QtCore.QSize(48, 30))
        self.details_view.setSortingEnabled(True)
        self.details_view.sortByColumn(2, Qt.DescendingOrder)
        for c, w_ in enumerate((215, 125, 128, 112, 84, 70, 100)):
            self.details_view.setColumnWidth(c, w_)
        if not items:
            self.empty_lbl.setText("Nothing here yet.\n\nTraining sessions appear here as soon as you start a "
                                   "training run (they are saved automatically in the workspace).\n"
                                   "Start with “New BB-8 model” or the training setup wizard on the left."
                                   if not self.search.text() else "No session matches the search.")
            self.stack.setCurrentWidget(self.empty_lbl)
        else:
            self.stack.setCurrentWidget(self.details_view if self.btn_details.isChecked() else self.icons)
            (self.details_view.setCurrentItem(self.details_view.topLevelItem(0)) if self.btn_details.isChecked()
             else self.icons.setCurrentRow(0))
        self._selection_changed()

    def _set_view(self, mode: str):
        self.settings.setValue("start/view", mode)
        if hasattr(self, "items"):
            self._fill()

    # ------------------------------------------------------------------ selection
    def selected(self) -> Optional[SessionInfo]:
        if self.stack.currentWidget() is self.icons:
            it = self.icons.currentItem()
            return it.data(Qt.UserRole) if it and it.isSelected() else None
        if self.stack.currentWidget() is self.details_view:
            it = self.details_view.currentItem()
            return it.data(0, Qt.UserRole) if it else None
        return None

    def _selection_changed(self):
        s = self.selected()
        for b in (self.btn_open, self.btn_folder):
            b.setEnabled(s is not None)
        self.btn_resume.setVisible(bool(s and s.kind in ("session", "bench_session")))
        self.btn_resume.setEnabled(bool(s and (s.has_latest or s.has_best)))
        if s is None:
            self.pv_img.clear()
            self.pv_name.setText("Select a session")
            self.pv_bar.setVisible(False)
            self.pv_info.setText("")
            return
        pm = QtGui.QPixmap(s.thumbnail) if s.thumbnail else QtGui.QPixmap()
        if pm.isNull():
            pm = placeholder_thumbnail(s.kind, QtCore.QSize(240, 150), self.dark)
        self.pv_img.setPixmap(pm.scaled(QtCore.QSize(240, 150), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.pv_name.setText(s.name)
        train = s.kind in ("session", "bench_session")
        self.pv_bar.setVisible(train and s.total > 0)
        self.pv_bar.setValue(int(s.progress * 1000))
        self.pv_bar.setFormat(f"{s.steps:,} / {s.total:,} steps" if s.total else "")
        rows = [("Type", KIND_LABEL[s.kind]), ("Modified", s.modified_text)]
        if train:
            rows += [("Status", s.status), ("Episodes", f"{s.episodes:,}")]
            if s.recent_survival_s is not None:
                rows.append(("Recent survival", f"{s.recent_survival_s:.1f} s (last 60 episodes)"))
            if s.recent_falls_pct is not None:
                rows.append(("Recent falls", f"{s.recent_falls_pct:.0f} %"))
            rows.append(("Saved models", ", ".join(x for x, on in (("best", s.has_best), ("latest", s.has_latest))
                                                   if on) or "none"))
        if s.model:
            rows.append(("Model", s.model))
        rows += [(k, str(v)) for k, v in s.details.items() if v != ""]
        self.pv_info.setText("<table cellspacing='0' cellpadding='2'>" + "".join(
            f"<tr><td style='color:#8b97ab;padding-right:8px'>{k}</td><td>{v}</td></tr>" for k, v in rows)
            + "</table>")

    # ------------------------------------------------------------------ actions
    def open_selected(self, resume: bool = False):
        s = self.selected()
        if s is None:
            return
        if s.kind in ("session", "bench_session"):
            self._finish("resume" if resume else "session", s.path)
        elif s.kind == "wizard":
            self._finish("wizard_session", s.path)
        elif s.kind == "project":
            self._finish("project", s.path)
        else:
            self._finish("preset", s.path)

    def _finish(self, action: str, path: Optional[str]):
        self.choice = (action, path)
        self.accept()

    def _show_in_folder(self):
        s = self.selected()
        if s:
            folder = s.path if os.path.isdir(s.path) else os.path.dirname(s.path)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    def _add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Add a folder with saved sessions", self.workspace)
        if not d:
            return
        folders = [f for f in self._extra_folders() if f != d] + [d]
        self.settings.setValue("start/folders", folders)
        it = QtWidgets.QListWidgetItem(os.path.basename(d.rstrip("/\\")) or d)
        it.setData(Qt.UserRole, "folder:" + d)
        it.setToolTip(d)
        self.places.addItem(it)
        self.refresh()
        self.places.setCurrentItem(it)

    def _context_menu(self, pos):
        s = self.selected()
        if s is None:
            return
        m = QtWidgets.QMenu(self)
        m.addAction("Open", self.open_selected)
        if s.kind in ("session", "bench_session"):
            m.addAction("Open and continue training", lambda: self.open_selected(resume=True))
            m.addAction("Rename…\tF2", self._rename)
        m.addAction("Show in folder", self._show_in_folder)
        if s.kind != "preset":
            m.addSeparator()
            m.addAction("Delete…\tDel", self._delete)
        m.exec(QtGui.QCursor.pos())

    def _rename(self):
        s = self.selected()
        if s is None or s.kind not in ("session", "bench_session"):
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename session", "Name shown in this window:", text=s.name)
        if ok and name.strip():
            rename_session(s, name.strip())
            self._fill()

    def _delete(self):
        s = self.selected()
        if s is None or s.kind == "preset":
            return
        what = "the session folder (models, checkpoints, progress log)" if os.path.isdir(s.path) else "the file"
        if QtWidgets.QMessageBox.question(
                self, "Delete", f"Delete “{s.name}”?\n\nThis removes {what}:\n{s.path}\n\nIt cannot be undone.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) \
                != QtWidgets.QMessageBox.Yes:
            return
        try:
            shutil.rmtree(s.path) if os.path.isdir(s.path) else os.remove(s.path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Delete", f"Could not delete:\n{e}")
        self.refresh()


class _SortItem(QtWidgets.QTreeWidgetItem):
    """Sort numeric/date columns by value, not by text."""

    def __lt__(self, other):
        tree = self.treeWidget()
        c = tree.sortColumn() if tree else 0
        a, b = self.data(c, Qt.UserRole + 1), other.data(c, Qt.UserRole + 1)
        if a is not None and b is not None:
            return a < b
        return self.text(c).lower() < other.text(c).lower()


__all__ = ["StartWindow", "SessionInfo", "scan_sessions", "read_training_session", "read_wizard_session",
           "read_preset", "rename_session", "placeholder_thumbnail", "THUMB_FILE"]
