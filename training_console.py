"""
training_console.py
===================

"Training console": a light view of what the training agents are doing, without any 3D rendering.

* a summary line (speed, episodes, falls and survival over the last 100 episodes, difficulty, uncertainty)
* one card per training environment: episode number, time in the episode, live tilt bar, return so far,
  the values of this episode (ball / head mass - shifted only by parameter uncertainty -, slope, latency, supply), whether the
  robot is a "shifted" one (parameter uncertainty), and how its previous episode ended
* a live tilt chart of all agents (last 20 s)
* an event feed: falls, evaluations, new best models, randomisation groups switching on, uncertainty changes

Everything shown comes from the training worker ("agents", "episode", "eval", "log" messages); the worker only
sends agent data while this view is open.
"""
from __future__ import annotations

import collections
import html
import time
from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from config_and_distributions import PLOT_PENS


class _AgentCard(QtWidgets.QFrame):
    def __init__(self, i: int, color: str):
        super().__init__()
        self.setObjectName("card")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(10, 7, 10, 7)
        v.setSpacing(3)
        top = QtWidgets.QHBoxLayout()
        self.title = QtWidgets.QLabel(f"<b style='color:{color}'>Agent {i + 1}</b>")
        self.tag = QtWidgets.QLabel("")
        self.tag.setObjectName("badge")
        self.tag.setVisible(False)
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.tag)
        v.addLayout(top)
        self.tilt = QtWidgets.QProgressBar()
        self.tilt.setRange(0, 300)                 # 0..30 deg in 0.1 deg
        self.tilt.setFixedHeight(14)
        self.tilt.setTextVisible(True)
        v.addWidget(self.tilt)
        self.line1 = QtWidgets.QLabel("waiting for data…")
        self.line2 = QtWidgets.QLabel("")
        self.line2.setObjectName("muted")
        self.line2.setWordWrap(True)
        self.line3 = QtWidgets.QLabel("")
        self.line3.setObjectName("muted")
        for w in (self.line1, self.line2, self.line3):
            v.addWidget(w)

    def update_from(self, a: dict, fall_deg: float) -> None:
        tilt = float(a.get("tilt", 0.0))
        self.tilt.setValue(int(min(300, tilt * 10)))
        self.tilt.setFormat(f"tilt {tilt:.1f}°")
        col = "#3ccf7e" if tilt < 5 else "#ffb300" if tilt < 0.6 * fall_deg else "#e5484d"
        self.tilt.setStyleSheet(f"QProgressBar::chunk {{ background: {col}; border-radius: 4px; }}")
        self.line1.setText(f"episode {a.get('ep', 0)}   t {a.get('t', 0.0):.1f} s   return {a.get('ret', 0.0):.0f}"
                           + (f"   push {a['push']:.0f} N" if a.get("push") else ""))
        d = a.get("draw") or {}
        self.line2.setText(f"ball {d.get('ball', 0):.2f} kg, head {d.get('head', 0):.2f} kg, slope "
                           f"{d.get('slope', 0):.1f}°, latency {d.get('latency', 0)}, supply ×{d.get('volt', 1):.2f}")
        last = a.get("last")
        if last:
            self.line3.setText(("<span style='color:#e5484d'>last episode: fell at "
                                if last.get("fell") else "<span style='color:#3ccf7e'>last episode: survived ")
                               + f"{last.get('s', 0):.1f} s</span>, return {last.get('ret', 0):.0f}")
        self.tag.setVisible(bool(a.get("shifted")))
        self.tag.setText("shifted robot")
        self.tag.setToolTip("This episode runs on a robot with every value shifted by the parameter uncertainty")


class TrainingConsole(QtWidgets.QWidget):
    """Central view mode 'Training console'."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        self.summary = QtWidgets.QLabel("No training is running. Start one (Training tab or the training setup "
                                        "wizard) and its agents appear here, live, without the 3D renderer.")
        self.summary.setObjectName("h2")
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        self.cards_box = QtWidgets.QWidget()
        self.cards = QtWidgets.QGridLayout(self.cards_box)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(6)
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(self.cards_box)
        sa.setMinimumHeight(150)
        v.addWidget(sa, 3)
        self.plot = pg.PlotWidget()
        self.plot.setMouseEnabled(False, False)
        self.plot.setLabel("left", "tilt [deg]")
        self.plot.setLabel("bottom", "seconds ago")
        self.plot.setMinimumHeight(140)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        v.addWidget(self.plot, 2)
        self.feed = QtWidgets.QTextEdit(readOnly=True)
        self.feed.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.feed.document().setMaximumBlockCount(400)
        self.feed.setMinimumHeight(120)
        v.addWidget(self.feed, 2)
        self._cards: List[_AgentCard] = []
        self._curves = []
        self._tilt_hist: Dict[int, collections.deque] = {}
        self.fall_deg = 30.0
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, fall_deg: float = 30.0) -> None:
        self.fall_deg = fall_deg
        self.recent = collections.deque(maxlen=100)          # (survival_s, fell)
        self.episodes = 0
        self.steps = 0
        self.rate_hist = collections.deque()
        self.difficulty: Optional[float] = None
        self.uncertainty: Optional[float] = None
        self._tilt_hist = {}
        self._falls: List[float] = []
        self._falls_t = time.time()

    def _ensure_cards(self, n: int) -> None:
        if len(self._cards) == n:
            return
        for c in self._cards:
            c.setParent(None)
            c.deleteLater()
        self._cards = []
        self.plot.clear()
        self._curves = []
        cols = 2 if n <= 4 else 4
        for i in range(n):
            col = PLOT_PENS[i % len(PLOT_PENS)]
            card = _AgentCard(i, col)
            self.cards.addWidget(card, i // cols, i % cols)
            self._cards.append(card)
            self._curves.append(self.plot.plot([], [], pen=pg.mkPen(col, width=1.4)))

    # ------------------------------------------------------------------ messages from the worker
    def on_message(self, m: dict) -> None:
        t = m.get("type")
        if t == "agents":
            self._agents(m)
        elif t == "episode":
            self.episodes += 1
            fell = bool(m.get("fallen")) if "fallen" in m else m.get("survival_s", 0) < m.get("max_episode_s", 1e9)
            self.recent.append((float(m.get("survival_s", 0.0)), fell))
            if fell:                          # grouped: an untrained policy falls every second
                self._falls.append(float(m.get("survival_s", 0.0)))
            self._flush_falls()
        elif t == "eval":
            self._event("#35a7ff", f"evaluation: survives {m.get('mean_survival_s', 0):.1f}/"
                                   f"{m.get('max_episode_s', 0):.0f} s, falls {m.get('falls', 0)}/"
                                   f"{m.get('episodes', 0)}, score {m.get('score', 0):.1f}"
                                   + ("  NEW BEST" if m.get("improved") else ""))
        elif t == "best":
            self._event("#3ccf7e", f"new best model saved (score {m.get('mean_return', 0):.1f})")
        elif t == "curriculum":
            self.difficulty = float(m.get("difficulty", 0.0))
        elif t == "uncertainty":
            self.uncertainty = float(m.get("percent", 0.0))
        elif t == "log":
            txt = str(m.get("text", ""))
            if any(k in txt for k in ("Randomisation", "Ramp", "uncertainty", "Curriculum", "Warm start")):
                self._event("#ff8a1f", txt)
        elif t == "status":
            self.steps = int(m.get("timesteps", self.steps))
            now = time.time()
            self.rate_hist.append((now, self.steps))
            while self.rate_hist and now - self.rate_hist[0][0] > 30:
                self.rate_hist.popleft()
        self._summary()

    def _flush_falls(self, force: bool = False) -> None:
        now = time.time()
        if self._falls and (force or now - self._falls_t > 5.0):
            n, short = len(self._falls), min(self._falls)
            self._event("#e5484d", f"{n} fall{'s' if n > 1 else ''} in the last {now - self._falls_t:.0f} s "
                                   f"(earliest after {short:.1f} s)" if n > 1 else
                        f"fall after {short:.1f} s")
            self._falls = []
        if force or now - self._falls_t > 5.0:
            self._falls_t = now

    def _event(self, color: str, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.feed.append(f"<span style='color:#8b97ab'>{stamp}</span>  <span style='color:{color}'>"
                         f"{html.escape(text)}</span>")

    def _agents(self, m: dict) -> None:
        agents = m.get("agents") or []
        if not agents:
            return
        self._ensure_cards(len(agents))
        now = time.time()
        for i, a in enumerate(agents):
            if not isinstance(a, dict):
                continue
            self._cards[i].update_from(a, self.fall_deg)
            h = self._tilt_hist.setdefault(i, collections.deque())
            h.append((now, float(a.get("tilt", 0.0))))
            while h and now - h[0][0] > 20:
                h.popleft()
            xs = np.array([p[0] - now for p in h])
            self._curves[i].setData(xs, np.array([p[1] for p in h]))

    def _summary(self) -> None:
        if not self.episodes and not self.steps:
            return
        rate = 0.0
        if len(self.rate_hist) > 1 and self.rate_hist[-1][0] > self.rate_hist[0][0]:
            rate = (self.rate_hist[-1][1] - self.rate_hist[0][1]) / (self.rate_hist[-1][0] - self.rate_hist[0][0])
        falls = sum(1 for _s, f in self.recent if f)
        surv = np.mean([s for s, _f in self.recent]) if self.recent else 0.0
        parts = [f"{self.steps:,} steps", f"{rate:,.0f} steps/s" if rate > 0 else "",
                 f"{self.episodes:,} episodes",
                 f"last {len(self.recent)}: {falls} falls, survival {surv:.1f} s" if self.recent else "",
                 f"difficulty {self.difficulty:.2f}" if self.difficulty is not None else "",
                 f"uncertainty ±{self.uncertainty:g} %" if self.uncertainty else ""]
        self.summary.setText("    ".join(p for p in parts if p))


__all__ = ["TrainingConsole"]
