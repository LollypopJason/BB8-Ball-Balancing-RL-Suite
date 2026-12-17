"""
gui_export.py
=============

Exports: policy files, C++, Jetson package, bench kits, screenshots and video. Part of the main window
(main_gui.MainWindow), split out of main_gui.py.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from typing import Optional

from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from config_and_distributions import create_experiment_bundle, task_workspace, timestamp
from cpp_guide import write_cpp_guide
from deployment_package import build_jetson_package
from gui_addons import (CppGuideDialog, ExportCppDialog, ReplayDialog, SensitivityDialog, export_timeline_video,
                        render_offscreen, save_png)
from rl_onnx_cpp_engine import PolicySnapshot, ensure_initial_policy, export_onnx, generate_cpp, load_onnx_snapshot


class ExportMixin:
    """Mixed into main_gui.MainWindow; uses its attributes."""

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

    # --------------------------------------------------------------- export
    def trained_model_path(self) -> Optional[str]:
        """The trained network of what is open (the model card's one), else the newest of this model type."""
        from model_status import find_model
        try:
            m = find_model(self.cfg, self.project_path, self.loaded_session_dir)
        except Exception:                      # noqa: BLE001 - a broken session folder: use the workspace copy
            m = None
        if m is not None and m.onnx:
            return m.onnx
        p = os.path.join(task_workspace(self.cfg), "best_policy.onnx")
        return p if os.path.isfile(p) else None

    def _best_or_initial(self) -> Optional[str]:
        p = self.trained_model_path()
        if p:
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
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export best policy", f"{self.cfg.model_type}_policy_{timestamp()}.onnx",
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

    def open_replay(self, path: Optional[str] = None):
        dlg = ReplayDialog(self, path if isinstance(path, str) else None)
        dlg.show()
        self._replay_dlg = dlg
        return dlg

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

    def export_rewards_csv(self):
        """Every reward function over time (not only the one being trained with), from the 3D view's timeline;
        plus the training run's per-episode returns of every reward function when a session exists."""
        from reward_export import write_reward_csv
        if not any("reward_" in k for f in list(self.recorder.frames)[-1:] for k in f["vals"]):
            QtWidgets.QMessageBox.information(
                self, "Reward functions", "Nothing recorded yet: run the 3D view (▶ Run sim) for a while with the "
                                          "BB-8 or the head-on-board model, then export.")
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export reward functions",
                                                       f"rewards_{self.cfg.model_type}_{timestamp()}.csv", "CSV (*.csv)")
        if not dst:
            return
        n = write_reward_csv(self.recorder.frames, dst)
        extra = ""
        src = os.path.join(self.trainer.session_dir or "", "training_progress.csv")
        if self.trainer.session_dir and os.path.isfile(src):
            shutil.copy2(src, os.path.splitext(dst)[0] + "_per_episode.csv")
            extra = " (+ the training run's returns per episode, one column per reward function)"
        self.log(f"Reward functions exported -> {dst}: {n} steps{extra}")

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
