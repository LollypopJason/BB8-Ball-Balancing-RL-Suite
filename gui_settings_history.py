"""
gui_settings_history.py
=======================

Undo / redo of settings and the changed-from-default markers. Part of the main window (main_gui.MainWindow),
split out of main_gui.py.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6 import QtCore, QtWidgets
from config_and_distributions import AppConfig
from project import NOT_IN_PROJECT
from gui_widgets import MODEL_INDEX, _NO_DEFAULT, _alive


class SettingsHistoryMixin:
    """Mixed into main_gui.MainWindow; uses its attributes."""

    # ---------------------------------------------------------------- undo / redo of settings
    def _undo_snapshot(self) -> dict:
        d = self.cfg.to_dict()
        for k in NOT_IN_PROJECT:                 # theme, view mode, CPU share... are not "settings changes"
            d.pop(k, None)
        return d

    def _reset_undo(self) -> None:
        self._undo_stack, self._redo_stack = [], []
        if getattr(self, "_undo_timer", None) is not None:
            self._undo_timer.stop()
        self._undo_base = self._undo_snapshot()
        self._update_undo_actions()

    def _schedule_undo(self) -> None:
        """Changes are grouped: one undo step per burst (a spin box scrolled 20 clicks = one step)."""
        if getattr(self, "_undo_restoring", False) or getattr(self, "_undo_base", None) is None:
            return
        if getattr(self, "_undo_timer", None) is None:
            self._undo_timer = QtCore.QTimer(self)
            self._undo_timer.setSingleShot(True)
            self._undo_timer.setInterval(700)
            self._undo_timer.timeout.connect(self._commit_undo)
        self._undo_timer.start()

    def _commit_undo(self) -> None:
        if getattr(self, "_undo_base", None) is None:
            return
        snap = self._undo_snapshot()
        if snap != self._undo_base:
            self._undo_stack.append(self._undo_base)
            del self._undo_stack[:-100]
            self._undo_base = snap
            self._redo_stack = []
        self._update_undo_actions()

    def _restore_snapshot(self, snap: dict) -> None:
        keep = {k: getattr(self.cfg, k) for k in NOT_IN_PROJECT}
        cfg = AppConfig.from_dict(snap)
        for k, val in keep.items():
            setattr(cfg, k, val)
        self._undo_restoring = True
        try:
            self.cfg = cfg
            self._rebuild_config_ui()
            self.rebuild_sim()
        finally:
            self._undo_restoring = False
        self._undo_base = snap
        self.mark_dirty()
        self._update_undo_actions()

    def undo_config(self, *_):
        if self._undo_timer is not None and self._undo_timer.isActive():
            self._undo_timer.stop()
            self._commit_undo()
        if not self._undo_stack:
            return
        self._redo_stack.append(self._undo_base)
        self._restore_snapshot(self._undo_stack.pop())
        self.statusBar().showMessage("Undone", 2000)

    def redo_config(self, *_):
        if not self._redo_stack:
            return
        self._undo_stack.append(self._undo_base)
        self._restore_snapshot(self._redo_stack.pop())
        self.statusBar().showMessage("Redone", 2000)

    def _update_undo_actions(self) -> None:
        u, r = bool(getattr(self, "_undo_stack", None)), bool(getattr(self, "_redo_stack", None))
        if getattr(self, "act_undo", None) is not None:
            self.act_undo.setEnabled(u)
            self.act_redo.setEnabled(r)
        for key, b in getattr(self, "_undo_buttons", []):
            if _alive(b):
                b.setEnabled(u if key == "undo" else r)

    # ---------------------------------------------------------------- changed-from-default markers
    def _default_of(self, obj, attr):
        path = self._obj_paths.get(id(obj))
        if path is None:
            return _NO_DEFAULT
        d = self._defaults
        try:
            for p in path:
                d = d[p] if isinstance(p, int) else getattr(d, p)
            return d if attr is None else getattr(d, attr)
        except (AttributeError, IndexError, TypeError):
            return _NO_DEFAULT

    def _is_changed(self, obj, attr) -> Optional[bool]:
        dv = self._default_of(obj, attr)
        if dv is _NO_DEFAULT:
            return None
        cur = obj if attr is None else getattr(obj, attr)
        if isinstance(cur, float) and isinstance(dv, (int, float)):
            return abs(cur - dv) > 1e-9 * max(1.0, abs(dv))
        return cur != dv

    def _marker_target(self, widget):
        """The label of a form row, else the widget itself (check boxes carry their own text)."""
        if isinstance(widget, QtWidgets.QCheckBox):
            return widget
        cur = widget
        for _ in range(3):
            par = cur.parentWidget()
            lay = par.layout() if par is not None else None
            if isinstance(lay, QtWidgets.QFormLayout):
                lbl = lay.labelForField(cur)
                if lbl is None:                       # the field may sit inside a row layout
                    for r in range(lay.rowCount()):
                        it = lay.itemAt(r, QtWidgets.QFormLayout.FieldRole)
                        if it is not None and it.layout() is not None and it.layout().indexOf(cur) >= 0:
                            lbl = lay.itemAt(r, QtWidgets.QFormLayout.LabelRole)
                            lbl = lbl.widget() if lbl is not None else None
                            break
                if isinstance(lbl, QtWidgets.QLabel):
                    return lbl
            cur = par
            if cur is None:
                break
        return None

    def _update_changed_marker(self, obj, attr, widget) -> None:
        if not _alive(widget):
            return
        ch = self._is_changed(obj, attr)
        tgt = self._marker_target(widget)
        if tgt is None or ch is None:
            return
        if bool(tgt.property("changed")) != ch:
            tgt.setProperty("changed", ch)
            tgt.style().unpolish(tgt)
            tgt.style().polish(tgt)
        base = tgt.toolTip().split("\n● changed")[0]
        if ch:
            dv = self._default_of(obj, attr)
            dtxt = (f"{dv:g}" if isinstance(dv, float) else str(dv)) if attr is not None else "see Reset this tab"
            tgt.setToolTip(base + f"\n● changed from the default ({dtxt})")
        else:
            tgt.setToolTip(base)
        self._count_changed()

    def _refresh_changed_markers(self) -> None:
        for obj, attr, w in list(getattr(self, "_bound", [])):
            ch = self._is_changed(obj, attr)
            tgt = self._marker_target(w) if ch is not None else None
            if tgt is not None and ch:
                tgt.setProperty("changed", True)
                dv = self._default_of(obj, attr)
                dtxt = (f"{dv:g}" if isinstance(dv, float) else str(dv)) if attr is not None else "see Reset this tab"
                tgt.setToolTip(tgt.toolTip().split("\n● changed")[0] + f"\n● changed from the default ({dtxt})")
                tgt.style().unpolish(tgt)
                tgt.style().polish(tgt)
        self._count_changed()

    def changed_settings(self) -> List[Tuple[str, str, str]]:
        """(setting, current, default) for every field in the panel that differs from the factory default."""
        out, seen = [], set()
        for obj, attr, w in getattr(self, "_bound", []):
            key = (id(obj), attr)
            if key in seen or not self._is_changed(obj, attr):
                continue
            seen.add(key)
            path = ".".join(str(p) for p in self._obj_paths.get(id(obj), ())) + (f".{attr}" if attr else "")
            cur = obj if attr is None else getattr(obj, attr)
            dv = self._default_of(obj, attr)
            fmt = lambda x: f"{x:g}" if isinstance(x, float) else str(x)
            out.append((path, fmt(cur), fmt(dv)))
        return out

    def _count_changed(self) -> None:
        n = len(self.changed_settings())
        for lbl in getattr(self, "_changed_lbls", []):
            if _alive(lbl):
                lbl.setText(f"<span style='color:#35a7ff'>●</span> {n} changed" if n else "all defaults")

    def show_changed_settings(self, *_):
        rows = self.changed_settings()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Settings changed from the factory default")
        dlg.resize(760, 520)
        v = QtWidgets.QVBoxLayout(dlg)
        t = QtWidgets.QTableWidget(len(rows), 3)
        t.setHorizontalHeaderLabels(["Setting", "Now", "Default"])
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for i, row in enumerate(rows):
            for c, val in enumerate(row):
                t.setItem(i, c, QtWidgets.QTableWidgetItem(val))
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        v.addWidget(QtWidgets.QLabel(f"{len(rows)} setting(s) in the panel differ from the factory default."
                                     if rows else "Every setting in the panel is at its factory default."))
        v.addWidget(t, 1)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.show()
        self._changed_dlg = dlg
        return dlg

    def _rebuild_config_ui(self):
        self._schedule_undo()                # tab resets, presets, wizard 'apply': one undo step each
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
