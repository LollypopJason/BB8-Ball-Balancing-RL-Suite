"""
training_queue.py
=================

Training queue: line up several training runs (different settings or project files) and let them run one after
another, e.g. overnight. Each run gets its own session folder (config, checkpoints, best model, progress CSV) and
shows up in the start window's session browser like any other run.

The queue is stored in ``<workspace>/training_queue.json`` so it survives a restart of the app. Each entry keeps
the full settings it was queued with: changing the settings panel afterwards does not change queued runs.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from config_and_distributions import AppConfig

QUEUE_FILE = "training_queue.json"


@dataclass
class QueueItem:
    name: str
    config: Dict                                     # AppConfig.to_dict() at the time it was queued
    source: str = ""                                 # project file it came from ("" = the settings panel)
    state: str = "waiting"                           # waiting | running | done | stopped | failed
    session_dir: str = ""
    added: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))
    finished: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def cfg(self) -> AppConfig:
        return AppConfig.from_dict(self.config)

    def describe(self) -> str:
        t, n = self.config.get("training", {}), self.config.get("network", {})
        u = self.config.get("uncertainty", {})
        bits = [f"{t.get('algorithm', '?')}", f"{int(t.get('total_timesteps', 0)):,} steps",
                f"{t.get('n_envs', '?')} envs"]
        if int(n.get("obs_history", 1)) > 1:
            bits.append(f"memory {n['obs_history']}")
        if float(u.get("percent", 0) or 0) > 0:
            bits.append(f"uncertainty ±{u['percent']:g} %")
        return ", ".join(bits)


class TrainingQueue:
    def __init__(self, workspace_dir: str):
        self.path = os.path.join(os.path.abspath(workspace_dir), QUEUE_FILE)
        self.items: List[QueueItem] = []
        self.running = False                         # run the next item automatically when one finishes
        self.load()

    # ---------------------------------------------------------------- persistence
    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.items = [QueueItem(**it) for it in d.get("items", [])]
        except (OSError, ValueError, TypeError):
            self.items = []
        for it in self.items:                        # the app was closed during a run
            if it.state == "running":
                it.state = "stopped"

    def save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"format": "bb8-training-queue", "version": 1,
                           "items": [asdict(i) for i in self.items]}, f, indent=1)
        except OSError:
            pass

    # ---------------------------------------------------------------- editing
    def add(self, cfg: AppConfig, name: str, source: str = "") -> QueueItem:
        it = QueueItem(name=name, config=cfg.to_dict(), source=source)
        self.items.append(it)
        self.save()
        return it

    def remove(self, item_id: str) -> None:
        self.items = [i for i in self.items if i.id != item_id or i.state == "running"]
        self.save()

    def move(self, item_id: str, delta: int) -> None:
        idx = next((k for k, i in enumerate(self.items) if i.id == item_id), None)
        if idx is None:
            return
        j = max(0, min(len(self.items) - 1, idx + delta))
        self.items.insert(j, self.items.pop(idx))
        self.save()

    def clear_finished(self) -> None:
        self.items = [i for i in self.items if i.state in ("waiting", "running")]
        self.save()

    def requeue(self, item_id: str) -> None:
        for i in self.items:
            if i.id == item_id and i.state != "running":
                i.state, i.session_dir, i.finished = "waiting", "", ""
        self.save()

    # ---------------------------------------------------------------- running
    def waiting(self) -> List[QueueItem]:
        return [i for i in self.items if i.state == "waiting"]

    def current(self) -> Optional[QueueItem]:
        return next((i for i in self.items if i.state == "running"), None)

    def next_item(self) -> Optional[QueueItem]:
        w = self.waiting()
        return w[0] if w else None

    def mark(self, item: QueueItem, state: str, session_dir: str = "") -> None:
        item.state = state
        if session_dir:
            item.session_dir = session_dir
        if state in ("done", "stopped", "failed"):
            item.finished = time.strftime("%Y-%m-%d %H:%M")
        self.save()


STATE_LABEL = {"waiting": "waiting", "running": "▶ training", "done": "✓ done", "stopped": "stopped",
               "failed": "✗ failed"}


class QueueDialog(QtWidgets.QDialog):
    """Training → Queue…: the list of queued runs."""

    def __init__(self, mw):
        super().__init__(mw)
        self.mw = mw
        self.q: TrainingQueue = mw.train_queue
        self.setWindowTitle("Training queue")
        self.resize(900, 520)
        v = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel(
            "Runs here train one after another, each with the settings it was queued with (later changes in the "
            "settings panel do not affect them). Every run gets its own session folder; finished runs show up in "
            "the start window. Stop training pauses the queue.")
        info.setWordWrap(True)
        info.setObjectName("muted")
        v.addWidget(info)
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Name", "State", "Settings", "Session folder"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        for txt, fn, tip in (("Add current settings…", self.add_current, "Queue the settings in the panel now"),
                             ("Add project files…", self.add_files, "Queue one run per .bb8proj file"),
                             ("Up", lambda: self._move(-1), ""), ("Down", lambda: self._move(1), ""),
                             ("Remove", self._remove, "Remove the selected run (not the running one)"),
                             ("Run again", self._requeue, "Put a finished or stopped run back in the queue"),
                             ("Clear finished", self._clear, "")):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        bb = QtWidgets.QHBoxLayout()
        self.state = QtWidgets.QLabel("")
        self.state.setObjectName("h2")
        bb.addWidget(self.state, 1)
        self.btn_run = QtWidgets.QPushButton("▶ Start queue")
        self.btn_run.setObjectName("accent")
        self.btn_run.clicked.connect(self._toggle)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        bb.addWidget(self.btn_run)
        bb.addWidget(close)
        v.addLayout(bb)
        self.refresh()
        self._timer = QtCore.QTimer(self, interval=1000, timeout=self.refresh)
        self._timer.start()

    def _selected(self) -> Optional[str]:
        r = self.table.currentRow()
        if r < 0 or r >= len(self.q.items):
            return None
        return self.q.items[r].id

    def refresh(self) -> None:
        sel = self._selected()
        self.table.setRowCount(len(self.q.items))
        for r, it in enumerate(self.q.items):
            vals = [str(r + 1), it.name, STATE_LABEL.get(it.state, it.state), it.describe(),
                    os.path.basename(it.session_dir) if it.session_dir else ""]
            for c, val in enumerate(vals):
                cell = QtWidgets.QTableWidgetItem(val)
                if c == 1 and it.source:
                    cell.setToolTip(it.source)
                if c == 4 and it.session_dir:
                    cell.setToolTip(it.session_dir)
                self.table.setItem(r, c, cell)
            if it.id == sel:
                self.table.selectRow(r)
        self.table.resizeColumnsToContents()
        n = len(self.q.waiting())
        cur = self.q.current()
        if cur is not None:
            self.state.setText(f"Training “{cur.name}”, {n} waiting" + ("" if self.q.running else
                                                                        " (queue paused after this run)"))
        else:
            self.state.setText(f"{n} run{'s' if n != 1 else ''} waiting" + (" - queue running" if self.q.running
                                                                             else ""))
        busy = self.mw.trainer.running
        self.btn_run.setText("Pause queue" if self.q.running else "▶ Start queue")
        self.btn_run.setEnabled(self.q.running or (n > 0 and not (busy and cur is None)) or (busy and cur))
        self.btn_run.setToolTip("" if not busy or cur else "A training started by hand is running; the queue starts "
                                                          "when it has finished")

    def add_current(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "Add to queue", "Name for this run:",
                                                  text=self.mw.default_queue_name())
        if ok:
            self.q.add(self.mw.cfg, name.strip() or self.mw.default_queue_name(), self.mw.project_path or "")
            self.refresh()

    def add_files(self) -> None:
        from project import PROJECT_EXT, load_project
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Queue project files", os.path.join(os.path.abspath(self.mw.cfg.workspace_dir), "projects"),
            f"Projects (*{PROJECT_EXT});;Configuration presets (*.json)")
        bad = []
        for p in paths:
            try:
                cfg, meta = load_project(p, base=self.mw.cfg)
            except Exception as e:                   # noqa: BLE001 - listed below
                bad.append(f"{os.path.basename(p)}: {e}")
                continue
            self.q.add(cfg, (meta or {}).get("name") or os.path.splitext(os.path.basename(p))[0], p)
        if bad:
            QtWidgets.QMessageBox.warning(self, "Training queue", "Not added:\n" + "\n".join(bad))
        self.refresh()

    def _move(self, d: int) -> None:
        i = self._selected()
        if i:
            self.q.move(i, d)
            self.refresh()

    def _remove(self) -> None:
        i = self._selected()
        if i:
            self.q.remove(i)
            self.refresh()

    def _requeue(self) -> None:
        i = self._selected()
        if i:
            self.q.requeue(i)
            self.refresh()

    def _clear(self) -> None:
        self.q.clear_finished()
        self.refresh()

    def _toggle(self) -> None:
        if self.q.running:
            self.mw.pause_queue()
        else:
            self.mw.start_queue()
        self.refresh()

    def closeEvent(self, ev):
        self._timer.stop()
        super().closeEvent(ev)


__all__ = ["QueueItem", "TrainingQueue", "QueueDialog", "QUEUE_FILE"]
