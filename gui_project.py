"""
gui_project.py
==============

Project files, recent projects, sessions and the start window. Part of the main window (main_gui.MainWindow),
split out of main_gui.py.
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from PySide6 import QtGui, QtWidgets
from config_and_distributions import APP_NAME, APP_VERSION, AppConfig, default_config, timestamp
from gui_addons import render_offscreen, save_png
from project import PROJECT_EXT, load_project, save_project
from start_window import StartWindow, THUMB_FILE
from gui_widgets import MODEL_INDEX


class ProjectMixin:
    """Mixed into main_gui.MainWindow; uses its attributes."""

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
        self.schedule_card_refresh()

    def schedule_card_refresh(self, ms: int = 400) -> None:
        """Refresh the project / trained-model card a moment after the last change (it reads session folders)."""
        from PySide6.QtCore import QTimer
        t = getattr(self, "_card_timer", None)
        if t is None:
            t = self._card_timer = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(self.refresh_model_state)
        t.start(ms)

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
        from model_status import link_session        # runs trained before the first save belong to it now
        for d in {getattr(self.trainer, "session_dir", None), self.loaded_session_dir}:
            link_session(d, self.project_path, self.project_name())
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
        self._reset_undo()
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
        self.refresh_model_state()
        self._offer_trained_model()

    def _offer_trained_model(self) -> None:
        """Opening a project that has a trained network: say so, and offer what one does with it."""
        from model_status import find_model, MODEL_NAMES
        try:
            m = find_model(self.cfg, self.project_path, None)
        except Exception:                                  # noqa: BLE001
            m = None
        if m is None or QtGui.QGuiApplication.platformName() == "offscreen":
            return
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Trained model in this project")
        box.setIcon(QtWidgets.QMessageBox.Information)
        changed = (f"<p style='color:#e8a33d'>⚠ Settings changed since then: {', '.join(m.changed)}.</p>"
                   if m.changed else "<p>It was trained on exactly these settings.</p>")
        box.setText(f"<b>{self.project_name()}</b> has a trained network for the "
                    f"<b>{MODEL_NAMES.get(self.cfg.model_type, self.cfg.model_type)}</b>.")
        box.setInformativeText(f"<p>{m.name} ({m.when})<br>{m.summary()}</p>{changed}"
                               "<p>What do you want to do with it? (Also later: the card at the top of the "
                               "settings panel.)</p>")
        b_sim = box.addButton("▶ Simulate it", QtWidgets.QMessageBox.AcceptRole) if m.onnx else None
        b_cont = box.addButton("⟳ Continue training", QtWidgets.QMessageBox.AcceptRole) if m.resume else None
        box.addButton("Just open", QtWidgets.QMessageBox.RejectRole)
        box.exec()
        card = getattr(self, "model_card", None)
        if card is None:
            return
        if b_sim is not None and box.clickedButton() is b_sim:
            card.simulate()
        elif b_cont is not None and box.clickedButton() is b_cont:
            card.continue_training()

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
