"""
gui_training.py
===============

Training: start / stop, the worker messages, the banner and the queue. Part of the main window
(main_gui.MainWindow), split out of main_gui.py.
"""
from __future__ import annotations

import collections
import os
import shutil
import time
from typing import Callable, Optional

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import QTimer, Qt
from config_and_distributions import AppConfig, THEMES, is_bench_task, task_workspace, timestamp
from project import NOT_IN_PROJECT
from rl_onnx_cpp_engine import PolicySnapshot, allowed_cores, ensure_initial_policy, load_session, save_session
from gui_widgets import MODEL_INDEX, _alive


class TrainingMixin:
    """Mixed into main_gui.MainWindow; uses its attributes."""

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
        self.tb_numbers.setMinimumWidth(120)                # never squeezed to one word per line (and the
        #                                                    window still fits a 1600 px screen)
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

    # ------------------------------------------------------------- training
    def start_training(self, *_, cfg: Optional[AppConfig] = None, queue_item=None):
        """Start training with the settings in the panel, or with ``cfg`` (a queued run: the panel is untouched)."""
        if self.trainer.running:
            return
        if cfg is None and self.train_queue.running:
            self.pause_queue("a training was started by hand")
        cfg = cfg or self.cfg
        resume, sess = (None, None) if queue_item is not None else (self.resume_path, self.loaded_session_dir)
        bench = is_bench_task(cfg)
        if cfg.model_type not in ("bb8", "stepper_bench", "head_board"):
            QtWidgets.QMessageBox.information(
                self, "Training", "Training works with the 'Parametric BB-8 Ballbot' (balancing), the 'Stepper "
                                  "Bench' (motor control) and the 'Head only on tilting board' models. Switch the "
                                  "model selector to one of them.")
            return
        snap_path = os.path.join(task_workspace(cfg), "initial_policy.json")
        need_new = True
        if os.path.isfile(snap_path):
            s = PolicySnapshot.load_json(snap_path)
            from rl_onnx_cpp_engine import _io_spec
            names, _sc, acts = _io_spec(cfg)
            need_new = (s.layer_sizes()[1:-1] != list(cfg.network.hidden_layers) or
                        s.obs_names != names or s.n_act != len(acts))
        if need_new:
            ensure_initial_policy(cfg, force=True)
            self.log("Generated new initial_policy.onnx for the current architecture")
        self.train_plots.clear()
        self.train_plots.set_task(cfg.bench_rl.task if bench else
                                  "head_board" if cfg.model_type == "head_board" else "")
        if bench:
            self.log(f"Training the STEPPER BENCH ({cfg.bench_rl.task} task) - results in "
                     f"{task_workspace(cfg)}")
        if cfg.model_type == "head_board":
            self.log(f"Training the HEAD ON A TILTING BOARD ('{cfg.head_board.task}' task) - results in "
                     f"{task_workspace(cfg)}")
        self.console.reset(fall_deg=cfg.episode.fall_tilt_deg)
        self.trainer.start(cfg, resume_path=resume, session_dir=sess)
        self.trainer.send(cmd="set_console", on=self.cfg.viewer.mode == "console")
        self._save_thumbnail(self.trainer.session_dir)
        self._write_session_meta(self.trainer.session_dir, {"queue": queue_item.name, "project_name": queue_item.name,
                                                            "project": queue_item.source or None}
                                 if queue_item is not None else None)
        if queue_item is not None:
            self.train_queue.mark(queue_item, "running", self.trainer.session_dir)
            self.log(f"Queue: training “{queue_item.name}” ({len(self.train_queue.waiting())} more waiting)")
        self.trainer.send(cmd="set_visual", on=self.cfg.viewer.mode == "grid", count=self.grid_count.value())
        if self.cfg.viewer.mode == "grid":
            self._release_local_grid()
            self.stack.setCurrentWidget(self.grid)
            self.grid.set_count(self.grid_count.value())
        self.progress.setRange(0, cfg.training.total_timesteps)
        self._train_total, self._train_ts = int(cfg.training.total_timesteps), 0
        self.log(f"Training started ({cfg.training.algorithm}, {cfg.training.n_envs} envs, "
                 f"{len(allowed_cores(cfg.resources.cpu_percent))} cores)"
                 + (f", resuming {resume}" if resume else ""))
        self.resume_path = None
        self._update_train_buttons()
        self._banner_start(("queue: " + queue_item.name + ", " if queue_item is not None else "")
                           + f"{cfg.training.algorithm}, {cfg.training.n_envs} parallel environments"
                           + (", stepper bench" if bench else "")
                           + (f", parameter uncertainty ±{cfg.uncertainty.percent:g} %"
                              if cfg.uncertainty.percent > 0 else ""))
        self.right_tabs.setCurrentWidget(self.train_plots)

    def pause_training(self):
        self.trainer.pause()
        self.train_lbl.setText("Pausing (checkpoint)…")

    def resume_training(self):
        self.trainer.resume()

    def stop_training(self):
        if self.train_queue.running:
            self.pause_queue("Stop training was pressed")
        self._train_stopped = True
        self.trainer.stop()
        self.train_lbl.setText("Stopping (saving final checkpoint)…")

    def _update_train_buttons(self):
        run = self.trainer.running
        self.btn_start.setEnabled(not run)
        self.btn_stop.setEnabled(run)
        if run != getattr(self, "_card_running", None):    # the model card: training now / trained / not yet
            self._card_running = run
            card = getattr(self, "model_card", None)
            if card is not None and _alive(card):
                card.refresh()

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
                self._train_failed = True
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
        cur = self.train_queue.current()
        if cur is not None:
            self.train_queue.mark(cur, "failed" if self._train_failed else "stopped" if self._train_stopped
                                  else "done")
        self._train_failed = self._train_stopped = False
        self._update_queue_button()
        if self.train_queue.running:
            QTimer.singleShot(1500, self._queue_next)

    # ---------------------------------------------------------------- training queue
    def default_queue_name(self) -> str:
        t = self.cfg.training
        n = int(t.total_timesteps)
        steps = f"{n / 1e6:.3g}M" if n >= 100_000 else f"{n:,}"
        return f"{self.project_name()} - {t.algorithm}, {steps} steps"

    def add_to_queue(self, *_):
        it = self.train_queue.add(self.cfg, self.default_queue_name(), self.project_path or "")
        self.log(f"Queued “{it.name}” ({len(self.train_queue.waiting())} waiting). Training → Queue… to run them.")
        self._update_queue_button()
        self.statusBar().showMessage(f"Added to the training queue: {it.name}", 4000)

    def open_queue(self, *_):
        from training_queue import QueueDialog
        dlg = QueueDialog(self)
        dlg.show()
        self._queue_dlg = dlg
        return dlg

    def start_queue(self):
        if not self.train_queue.waiting():
            return
        self.train_queue.running = True
        self.log("Training queue started")
        if not self.trainer.running:
            self._queue_next()
        self._update_queue_button()

    def pause_queue(self, why: str = ""):
        if self.train_queue.running:
            self.train_queue.running = False
            self.log("Training queue paused" + (f" ({why})" if why else "") + ". The current run continues.")
        self._update_queue_button()

    def _queue_next(self):
        if not self.train_queue.running or self.trainer.running:
            return
        it = self.train_queue.next_item()
        if it is None:
            self.train_queue.running = False
            self.log("Training queue finished: every queued run is done")
            self._update_queue_button()
            return
        try:
            cfg = it.cfg()
        except Exception as e:                          # noqa: BLE001 - mark the item, go on with the next
            self.train_queue.mark(it, "failed")
            self.log(f"Queue: “{it.name}” has unreadable settings ({e}); skipped")
            QTimer.singleShot(0, self._queue_next)
            return
        for k in NOT_IN_PROJECT:                        # this PC's workspace, CPU share, view
            setattr(cfg, k, getattr(self.cfg, k))
        self.start_training(cfg=cfg, queue_item=it)
        self._update_queue_button()

    def _update_queue_button(self):
        b = getattr(self, "btn_queue", None)
        if b is None or not _alive(b):
            return
        n = len(self.train_queue.waiting())
        b.setText(f"Queue ({n})…" if n else "Queue…")
        b.setToolTip(f"{n} run(s) waiting" + (", queue running" if self.train_queue.running else ""))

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
        self._reset_undo()
        self.log(f"Session loaded from {d}" + (f"; 'Start' resumes from {model}" if model else ""))
        self.project_path = None              # a session is opened like an unsaved project; Save makes it one
        self.project_meta = {"name": os.path.basename(d.rstrip('/\\'))}
        self.mark_dirty(False)
        self.refresh_model_state()
        return True
