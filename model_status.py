"""
model_status.py
===============

"Does this project have a trained model, and on which settings was it trained?"

A project file (.bb8proj) holds the settings; the networks trained with it live in session folders
(``<task workspace>/sessions/session_<date>/``) whose ``session.json`` names the project. This module finds the
newest of those sessions for the open project (or the session that was opened directly), summarises it, and
lists which settings changed since it was trained. ``ModelStatusCard`` shows that at the top of the settings
panel, with the three things one does with it: watch it, continue training it, or start a new one.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

from config_and_distributions import AppConfig, migrate_config_dict

MODEL_NAMES = {"bb8": "BB-8 ballbot", "validation_rig": "Validation rig (1 motor)", "custom": "Imported model",
               "stepper_bench": "Stepper bench (motor + encoder)", "head_board": "Head only on tilting board"}
TASK_DIRS = ("", "stepper_bench_rl", "head_board_rl")          # robot, bench, head (see task_workspace)
# settings that matter for a trained network, per model, with the tab they are on
SECTIONS = {
    "bb8": [("robot", "Robot"), ("randomization", "Randomization"), ("terrain", "Terrain"),
            ("disturbance", "Terrain"), ("episode", "Episode"), ("rewards", "Episode"), ("network", "Training"),
            ("training", "Training"), ("uncertainty", "Training")],
    "stepper_bench": [("bench", "Bench"), ("bench_rl", "Bench"), ("network", "Training")],
    "head_board": [("head_board", "Head test"), ("robot", "Robot"), ("network", "Training")],
}
IGNORED = {("training", "total_timesteps"), ("training", "n_envs")}     # changing these does not change the task


@dataclass
class TrainedModel:
    session_dir: str
    name: str
    model_type: str
    modified: float
    steps: int = 0
    total: int = 0
    episodes: int = 0
    survival_s: Optional[float] = None
    falls_pct: Optional[float] = None
    onnx: Optional[str] = None                   # best network as .onnx (for the 3D view / export)
    resume: Optional[str] = None                 # SB3 checkpoint training continues from
    linked: bool = True                          # False: newest of this model type, not tied to the project
    changed: List[str] = field(default_factory=list)   # tabs whose settings differ from the training

    @property
    def progress(self) -> float:
        return min(1.0, self.steps / self.total) if self.total else 0.0

    @property
    def when(self) -> str:
        import datetime as _dt
        return _dt.datetime.fromtimestamp(self.modified).strftime("%d %b %Y, %H:%M")

    def summary(self) -> str:
        bits = [f"{_si(self.steps)} training steps"]
        if self.total and self.steps:
            bits[0] += f" of {_si(self.total)}" + (" (finished)" if self.progress >= 0.98
                                                     else f" (stopped at {100 * self.progress:.0f} %)")
        if self.survival_s is not None:
            bits.append(f"lately survives {self.survival_s:.1f} s per episode")
        return ", ".join(bits)


def _si(n: int) -> str:
    return f"{n / 1e6:.2f} M" if n >= 1e6 else f"{n / 1e3:.0f} k" if n >= 1e3 else str(n)


def _norm(p: Optional[str]) -> str:
    return os.path.normcase(os.path.abspath(p)) if p else ""


def session_dirs(workspace: str) -> List[str]:
    out = []
    for sub in TASK_DIRS:
        root = os.path.join(workspace, sub, "sessions")
        if os.path.isdir(root):
            out += [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    return out


def _session_meta(d: str) -> dict:
    try:
        with open(os.path.join(d, "session.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def read_model(d: str) -> Optional[TrainedModel]:
    """Summary of one session folder, or None when it holds no trained network."""
    from start_window import read_training_session
    info = read_training_session(d)
    if info is None:
        return None
    onnx = os.path.join(d, "best_policy.onnx")
    resume = next((os.path.join(d, f) for f in ("latest_model.zip", "best_model.zip")
                   if os.path.isfile(os.path.join(d, f))), None)
    if not os.path.isfile(onnx) and resume is None:
        return None
    try:
        with open(os.path.join(d, "config.json")) as f:
            mt = json.load(f).get("model_type", "bb8")
    except (OSError, ValueError):
        mt = "bb8"
    return TrainedModel(session_dir=d, name=info.name, model_type=mt, modified=info.modified, steps=info.steps,
                        total=info.total, episodes=info.episodes, survival_s=info.recent_survival_s,
                        falls_pct=info.recent_falls_pct, onnx=onnx if os.path.isfile(onnx) else None, resume=resume)


def _same_kind(model_type: str, other: str) -> bool:
    robot = ("bb8", "custom", "validation_rig")
    return model_type == other or (model_type in robot and other in robot)


def project_models(workspace: str, project_path: Optional[str], model_type: Optional[str] = None) -> List[TrainedModel]:
    """Trained sessions of this project file, newest first (optionally only those of one model type)."""
    if not project_path:
        return []
    want = _norm(project_path)
    out = []
    for d in session_dirs(workspace):
        if _norm(_session_meta(d).get("project")) != want:
            continue
        m = read_model(d)
        if m and (model_type is None or _same_kind(model_type, m.model_type)):
            out.append(m)
    out.sort(key=lambda m: m.modified, reverse=True)
    return out


def changed_tabs(cfg: AppConfig, session_dir: str) -> List[str]:
    """Tabs whose settings differ from the ones the session was trained with."""
    try:
        with open(os.path.join(session_dir, "config.json")) as f:
            old = AppConfig.from_dict(migrate_config_dict(json.load(f))).to_dict()
    except (OSError, ValueError, TypeError, KeyError):
        return []
    new = cfg.to_dict()
    tabs: List[str] = []
    for sec, tab in SECTIONS.get(cfg.model_type, SECTIONS["bb8"]):
        a, b = old.get(sec), new.get(sec)
        if isinstance(a, dict) and isinstance(b, dict):
            diff = any(a.get(k) != b.get(k) for k in set(a) | set(b) if (sec, k) not in IGNORED)
        else:
            diff = a != b
        if diff and tab not in tabs:
            tabs.append(tab)
    return tabs


def find_model(cfg: AppConfig, project_path: Optional[str], loaded_session: Optional[str] = None,
               fallback_dir: Optional[str] = None) -> Optional[TrainedModel]:
    """The trained network that belongs to what is open: the session opened directly, else the project's newest
    session of this model type, else (not tied to the project) the newest network of this model type."""
    ws = os.path.abspath(cfg.workspace_dir)
    m = read_model(loaded_session) if loaded_session and os.path.isdir(loaded_session) else None
    if m is None:
        ms = project_models(ws, project_path, cfg.model_type)
        m = ms[0] if ms else None
    if m is None and fallback_dir:
        onnx = os.path.join(fallback_dir, "best_policy.onnx")
        if os.path.isfile(onnx):
            cands = [x for x in (read_model(d) for d in session_dirs(ws)) if x and x.onnx
                     and _same_kind(cfg.model_type, x.model_type)
                     and os.path.dirname(os.path.dirname(x.session_dir)) == os.path.abspath(fallback_dir)]
            cands.sort(key=lambda x: x.modified, reverse=True)
            m = cands[0] if cands else TrainedModel(session_dir=fallback_dir, name="Last trained network",
                                                     model_type=cfg.model_type, modified=os.path.getmtime(onnx),
                                                     onnx=onnx)
            m.linked = False
    if m is not None and os.path.isfile(os.path.join(m.session_dir, "config.json")):
        m.changed = changed_tabs(cfg, m.session_dir)
    return m


def link_session(session_dir: Optional[str], project_path: Optional[str], project_name: str) -> None:
    """A run started before the project was saved belongs to it once it is saved."""
    if not session_dir or not project_path or not os.path.isdir(session_dir):
        return
    p = os.path.join(session_dir, "session.json")
    meta = _session_meta(session_dir)
    if meta.get("project"):
        return
    meta.update({"project": project_path, "project_name": project_name})
    try:
        with open(p, "w") as f:
            json.dump(meta, f, indent=2)
    except OSError:
        pass


# ------------------------------------------------------------------------------------------- the card (Qt)
def _qt():
    from PySide6 import QtCore, QtWidgets
    return QtCore, QtWidgets


class ModelStatusCard:
    """Factory for the card widget (kept lazy so this module imports without Qt)."""

    def __new__(cls, mw):
        QtCore, QtWidgets = _qt()

        class _Card(QtWidgets.QFrame):
            def __init__(self, mw_):
                super().__init__()
                self.mw = mw_
                self.model: Optional[TrainedModel] = None
                self.setObjectName("modelCard")
                v = QtWidgets.QVBoxLayout(self)
                v.setContentsMargins(10, 8, 10, 8)
                v.setSpacing(3)
                self.title = QtWidgets.QLabel()
                self.title.setObjectName("modelCardTitle")
                self.title.setWordWrap(True)
                v.addWidget(self.title)
                self.state = QtWidgets.QLabel()
                self.state.setObjectName("modelCardState")
                self.state.setWordWrap(True)
                v.addWidget(self.state)
                self.detail = QtWidgets.QLabel()
                self.detail.setObjectName("muted")
                self.detail.setWordWrap(True)
                self.detail.setTextFormat(QtCore.Qt.RichText)
                v.addWidget(self.detail)
                row = QtWidgets.QHBoxLayout()
                row.setSpacing(4)
                self.b_sim = QtWidgets.QPushButton("▶ Simulate it")
                self.b_sim.setToolTip("Let the trained network drive the 3D view (watching only, nothing is trained)")
                self.b_cont = QtWidgets.QPushButton("⟳ Continue training")
                self.b_cont.setObjectName("accent")
                self.b_cont.setToolTip("Train this network further, in the same session folder, with the settings "
                                       "as they are now")
                self.b_new = QtWidgets.QPushButton("Train new")
                self.b_new.setToolTip("Start a new network from scratch (the trained one is kept in its session)")
                self.b_stop = QtWidgets.QPushButton("■ Stop training")
                self.b_stop.setObjectName("danger")
                self.b_exp = QtWidgets.QPushButton("Export…")
                self.b_exp.setToolTip("Save this trained network as .onnx (+ .json), e.g. for the Jetson")
                for b, fn in ((self.b_sim, self.simulate), (self.b_cont, self.continue_training),
                              (self.b_new, self.train_new), (self.b_stop, lambda: self.mw.stop_training()),
                              (self.b_exp, lambda: self.mw.export_best_onnx())):
                    b.clicked.connect(fn)
                    row.addWidget(b)
                row.addStretch(1)
                v.addLayout(row)
                self.refresh()

            # ---------------------------------------------------------------- state
            def refresh(self):
                mw = self.mw
                cfg = mw.cfg
                from config_and_distributions import task_workspace
                running = bool(getattr(getattr(mw, "trainer", None), "running", False))
                try:
                    self.model = find_model(cfg, mw.project_path, mw.loaded_session_dir,
                                            fallback_dir=task_workspace(cfg))
                except Exception:                       # a broken session folder must not break the window
                    self.model = None
                m = self.model
                proj = mw.project_name() + (" *" if getattr(mw, "project_dirty", False) else "")
                kind = MODEL_NAMES.get(cfg.model_type, cfg.model_type)
                if cfg.model_type == "head_board":
                    kind += " - " + ("stay at start" if cfg.head_board.task != "climb" else "drive uphill")
                elif cfg.model_type == "stepper_bench":
                    kind += f" - {cfg.bench_rl.task} task"
                self.title.setText(f"<b>{proj}</b> &nbsp;·&nbsp; {kind}")
                if running:
                    self._set_state("run", "● TRAINING NOW")
                    sd = getattr(mw.trainer, "session_dir", "") or ""
                    self.detail.setText(f"Results go to <i>{os.path.basename(sd)}</i>. Watch it in Training "
                                        "Progress (right) or the Agent grid / Console views.")
                elif m is None:
                    self._set_state("none", "○ NOT TRAINED YET")
                    self.detail.setText("This project has no trained network for this model. Press <b>Train new</b>"
                                        " (or the Train button of this model's tab).")
                else:
                    if m.linked:
                        self._set_state("ok", "✔ TRAINED MODEL IN THIS PROJECT")
                        txt = f"Last trained {m.when} ({m.name})<br>{m.summary()}"
                    else:
                        self._set_state("other", "◐ NO MODEL SAVED WITH THIS PROJECT")
                        txt = (f"The last network trained for this model type ({m.name}, {m.when}) can still be "
                               f"simulated or trained further.<br>{m.summary()}")
                    if m.changed:
                        txt += ("<br><span style='color:#e8a33d'>⚠ Settings changed since this training: "
                                + ", ".join(m.changed) + ". Continue training uses the new settings.</span>")
                    elif m.linked and os.path.isfile(os.path.join(m.session_dir, "config.json")):
                        txt += "<br>Trained on the settings you see now."
                    self.detail.setText(txt)
                has = m is not None
                self.b_sim.setVisible(has and not running)
                self.b_sim.setEnabled(bool(has and m.onnx))
                self.b_cont.setVisible(has and not running and m.resume is not None)
                self.b_exp.setVisible(has and bool(m and m.onnx))
                self.b_new.setVisible(not running)
                self.b_new.setObjectName("" if has else "accent")
                self.b_new.style().unpolish(self.b_new)
                self.b_new.style().polish(self.b_new)
                self.b_stop.setVisible(running)

            def _set_state(self, key: str, text: str):
                self.state.setText(text)
                for w in (self, self.state):
                    w.setProperty("state", key)
                    w.style().unpolish(w)
                    w.style().polish(w)

            # -------------------------------------------------------------- actions
            def simulate(self):
                if self.model and self.model.onnx:
                    self.mw.use_trained_model(self.model.onnx)

            def continue_training(self):
                m = self.model
                if m is None or m.resume is None:
                    return
                self.mw.resume_path = m.resume
                self.mw.loaded_session_dir = m.session_dir
                self.mw.start_training()

            def train_new(self):
                self.mw.resume_path = None
                self.mw.loaded_session_dir = None
                self.mw.start_training()

        return _Card(mw)


__all__ = ["TrainedModel", "find_model", "project_models", "changed_tabs", "link_session", "ModelStatusCard",
           "MODEL_NAMES"]
