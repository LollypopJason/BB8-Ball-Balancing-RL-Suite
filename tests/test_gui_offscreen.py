"""End-to-end GUI exercise with an offscreen Qt platform.

Run:  QT_QPA_PLATFORM=offscreen MUJOCO_GL=osmesa python tests/test_gui_offscreen.py
(without a GL library the viewport shows 'Renderer unavailable' but all logic still runs)
"""
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

import main_gui as G  # noqa: E402
from config_and_distributions import default_config  # noqa: E402
from mjcf_generator import generate_bb8_xml  # noqa: E402

TMP = tempfile.mkdtemp(prefix="bb8_gui_")


def pump(app, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        time.sleep(0.005)


def wait_until(app, cond, timeout=20.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    return cond()


SHOWN = []          # friendly error dialogs shown during the test


def patch_dialogs(paths):
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (paths.pop(0), ""))
    QtWidgets.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: TMP)
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (paths.pop(0), ""))
    QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.critical = staticmethod(lambda *a, **k: print("CRITICAL:", a[1:3]))
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("WARNING:", a[1:3]))
    import friendly_errors
    friendly_errors._MODAL = False                       # error dialogs must never block the test
    _orig_show = friendly_errors.show_error
    G.show_error = lambda *a, **k: SHOWN.append(_orig_show(*a, **k)) or SHOWN[-1]
    QtWidgets.QInputDialog.getItem = staticmethod(lambda p, t, l, items, *a, **k: (items[0], True))


def main():
    from PySide6 import QtCore
    QtCore.QStandardPaths.setTestModeEnabled(True)      # never touch the user's real settings
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    cfg = default_config()
    cfg.workspace_dir = os.path.join(TMP, "ws")
    win = G.MainWindow(cfg)
    win.show()
    pump(app, 0.5)
    assert not win.sim_running and len(win.recorder) == 0, "the simulation must not start by itself"
    # a single '&' in a group box / button / dock title is eaten by Qt (shown as an underscore shortcut)
    import re
    from setup_wizard import SetupTrainingWizard
    wiz = SetupTrainingWizard(win)
    single = re.compile(r"(?<!&)&(?!&)")
    bad = []
    for wd in win.findChildren(QtWidgets.QWidget):
        txt = (wd.title() if isinstance(wd, QtWidgets.QGroupBox) else wd.text()
               if isinstance(wd, QtWidgets.QAbstractButton) else wd.windowTitle()
               if isinstance(wd, QtWidgets.QDockWidget) else "")
        if txt and single.search(txt.replace("&&", "")):
            bad.append(txt)
    assert not bad, bad
    wiz.close()
    # lengths are shown in mm but stored in metres
    mm = [sp for sp in win.cfg_tabs.widget(0).findChildren(QtWidgets.QDoubleSpinBox) if sp.suffix() == " mm"]
    wd = next(sp for sp in mm if abs(sp.value() - 58.0) < 1e-6)            # wheel diameter
    wd.setValue(60.0)
    assert abs(win.cfg.robot.wheel_diameter_m - 0.060) < 1e-9, win.cfg.robot.wheel_diameter_m
    wd.setValue(58.0)
    # the help area shows the description of the field you point at
    win._show_field_help(wd)
    assert "Wheel diameter" in win.help_panel.text() and len(win.help_panel.text()) > 40
    win.telemetry.fixed.setChecked(True)
    assert win.telemetry.plots[0][0].getViewBox().viewRange()[1] == [-10, 10]
    win.telemetry.fixed.setChecked(False)
    win.toggle_sim()                                   # Run Sim
    pump(app, 1.0)
    env = win.sim
    assert isinstance(env, G.BB8BalanceEnv)
    assert len(win.recorder) > 0, "simulation did not advance"

    # live target
    win.on_target_picked(0.5, 0.3)
    assert np.allclose(win.sim.target, [0.5, 0.3]) and win.sim.target_enabled

    # inspector: select head, edit mass, persists across reset
    head = win.sim.head_bid
    win.on_body_selected(head, -1)
    assert win.viewport.highlight_geoms, "no highlight"
    win.prop_edits["mass"].setText("1.234")
    win.apply_properties()
    win.reset_episode()
    assert abs(win.sim.model.body_mass[win.sim.head_bid] - 1.234) < 1e-9, win.sim.model.body_mass[win.sim.head_bid]

    # XML edit of a geom + recompile
    gid = win.sim.model.geom("head_dome").id
    win.on_body_selected(head, gid, from_tree=True)
    xml = win.xml_edit.toPlainText()
    assert "head_dome" in xml
    win.xml_edit.setPlainText(xml.replace('material="head_mat"', 'material="head_mat" rgba="0.2 0.3 0.9 1"'))
    win.apply_xml()
    assert win.sim.xml_override and 'rgba="0.2 0.3 0.9 1"' in win.sim.xml
    win.revert_xml()
    assert win.sim.xml_override is None

    # zenith slider -> procedural rebuild
    win.zenith_slider.setValue(400)
    assert wait_until(app, lambda: abs(win.sim.frames[0].zenith - np.radians(40)) < 1e-6)

    # pause / scrub / live
    assert wait_until(app, lambda: len(win.recorder) > 5)
    win.toggle_sim()
    n = len(win.recorder)
    assert n > 5
    win.slider.setValue(n // 2)
    assert win.scrubbing
    win._go_live()
    assert win.sim_running and not win.scrubbing

    # validation rig
    win._model_changed(0)
    win.rig_slider.setValue(150)
    assert wait_until(app, lambda: len(win.recorder) > 3)
    assert isinstance(win.sim, G.ValidationRigSim)
    assert "enc_vel_rads" in win.recorder.arrays()
    win._model_changed(1)

    # theme toggle
    win.apply_theme("light")
    win.apply_theme("dark")

    # local grid
    win.grid_count.setValue(4)
    win.set_mode("grid")
    pump(app, 0.8)
    # before training the grid shows no demo robots (they looked like training), only an explanation
    assert len(win.grid_envs) == 0 and win.stack.currentWidget() is win.grid_idle

    # training streamed into the grid
    win.cfg.training.n_envs = 2
    win.cfg.training.vec_env = "dummy"
    win.cfg.training.n_steps = 256
    win.cfg.training.batch_size = 128
    win.cfg.training.n_epochs = 1
    win.cfg.training.total_timesteps = 1536
    win.cfg.training.best_window_episodes = 2
    win.cfg.training.bc_samples = 4000          # tiny warm start for the test
    win.cfg.training.bc_epochs = 3
    win.cfg.training.bc_dagger_rounds = 1
    win.cfg.training.value_warmup_epochs = 2
    win.cfg.training.eval_episodes, win.cfg.training.eval_seconds = 1, 3.0
    # parameter uncertainty: tab widgets -> cfg, scheduled to start part-way through this short run
    win.unc_start.setValue(512)
    win.unc_frac.setValue(100)
    win.unc_pct.setValue(5.0)
    u = win.cfg.uncertainty
    assert (u.percent, u.episode_fraction, u.start_after_steps) == (5.0, 1.0, 512), u
    win.start_training()
    # the running training is impossible to miss: banner above the 3D view + progress in the window title
    assert win.train_banner.isVisibleTo(win) and win.tb_stop.isVisibleTo(win), "no training banner"
    assert "Training" in win.windowTitle()
    seen_states = set()
    streamed = []
    acks = []
    assert wait_until(app, lambda: any("Warm start done" in b.text() for b in [win.log_box.document().lastBlock()])
                      or "warm-start" not in win.train_lbl.text() and win.train_plots.steps, 240)
    if win.trainer.running:
        win._request_worker("save", ("checkpoint",), lambda ok: acks.append(ok))
        wait_until(app, lambda: acks, 60)
        assert acks in ([True], [False]), acks
    t0 = time.time()
    while (win.trainer.running or win.trainer.msg_q is not None and not win.train_plots.steps) and time.time() - t0 < 180:
        pump(app, 0.2)
        seen_states.add(win.tb_state.text())
        streamed.append(any(sl["model"] is not None for sl in win.grid.slots))
        if not win.trainer.running:
            break
    pump(app, 1.0)
    assert win.train_plots.steps, "no training episodes received"
    assert seen_states & {"Training", "Warm start"}, seen_states
    assert wait_until(app, lambda: win.tb_state.text() == "Training finished", 30), win.tb_state.text()
    assert win.tb_close.isVisibleTo(win) and not win.tb_stop.isVisibleTo(win)
    assert "Training" not in win.windowTitle(), win.windowTitle()
    win.tb_close.click()
    assert not win.train_banner.isVisibleTo(win)

    # start window: the run just made is in the session browser (with its picture) and opens from there
    from start_window import StartWindow
    sess_dir = win.trainer.session_dir
    assert os.path.isfile(os.path.join(sess_dir, "thumbnail.png")), "no session thumbnail"
    sw = StartWindow(win, win.cfg.workspace_dir, win.settings, G.APP_NAME, G.APP_VERSION)
    found = [it for it in sw.items if os.path.abspath(it.path) == os.path.abspath(sess_dir)]
    assert found and found[0].steps > 0 and found[0].thumbnail and found[0].episodes > 0, found
    sw.btn_details.setChecked(True)
    assert sw.details_view.topLevelItemCount() >= 1 and sw.selected() is not None
    sw.btn_icons.setChecked(True)
    sw.search.setText("no such session xyz")
    assert sw.stack.currentWidget() is sw.empty_lbl
    sw.search.setText("")
    for i in range(sw.icons.count()):
        if os.path.abspath(sw.icons.item(i).data(QtCore.Qt.UserRole).path) == os.path.abspath(sess_dir):
            sw.icons.setCurrentRow(i)
    assert sw.selected() is not None and os.path.abspath(sw.selected().path) == os.path.abspath(sess_dir)
    sw.open_selected()
    assert sw.choice == ("session", sw.selected().path)
    win.apply_start_choice(*sw.choice)
    assert os.path.abspath(win.loaded_session_dir) == os.path.abspath(sess_dir) and win.resume_path
    win.apply_start_choice("new")
    assert win.loaded_session_dir is None and win.cfg.model_type == "bb8"
    log = win.log_box.toPlainText()
    assert "uncertainty" in log.lower() and "5" in log, "scheduled uncertainty never switched on"
    assert any(ln.pen.color().name() == "#ff5fa2" for _, ln in win.train_plots.markers), \
        "no uncertainty marker on the plots"
    win.set_uncertainty(0.0, 0.3, True, 0)
    assert win.unc_pct.value() == 0.0 and win.cfg.uncertainty.percent == 0.0
    assert any(streamed), "no streamed frames"

    # exports
    patch_dialogs([os.path.join(TMP, "best.onnx"), os.path.join(TMP, "tel.csv")])
    win.export_best_onnx()
    assert os.path.isfile(os.path.join(TMP, "best.onnx"))
    # C++ export through its options dialog, as a button click does (Qt passes checked=False)
    cpp_dir = os.path.join(TMP, "cpp_export")

    def _accept(dlg):
        dlg.folder.setText(cpp_dir)
        dlg.guide.setChecked(True)
        dlg.show_guide.setChecked(True)
        return QtWidgets.QDialog.Accepted
    from gui_addons import ExportCppDialog
    ExportCppDialog.exec = _accept
    files = win.export_cpp(False)
    for f in ("bb8_policy_inference.cpp", "bb8_policy_inference.h", "IMPLEMENTATION_GUIDE.md", "example_main.cpp",
              "io_diagram.svg"):
        assert os.path.isfile(os.path.join(cpp_dir, f)), f
    assert files["guide"].endswith("IMPLEMENTATION_GUIDE.md")
    gd = win._cpp_guide_dlg                      # the guide opens after the export
    assert gd.isVisible() and gd.tabs.count() >= 3 and "compute_commands" in gd.example_text
    gd.close()
    gd = win.show_cpp_guide(False)               # Help menu preview: nothing written, no question asked
    assert gd is not None and gd.folder is None
    gd.close()
    win.set_mode("single")
    pump(app, 0.5)
    win.export_csv()
    assert os.path.isfile(os.path.join(TMP, "tel.csv"))
    win.export_bundle()
    assert any(f.startswith("bb8_experiment_") and f.endswith(".zip") for f in os.listdir(TMP))

    # policy driving
    win.set_policy("best")
    pump(app, 0.5)
    assert win.policy is not None

    # imports: MJCF (recognised as BB-8), STL head shell, URDF
    xml_p = os.path.join(TMP, "exported_bb8.xml")
    with open(xml_p, "w") as f:
        f.write(generate_bb8_xml(default_config()))
    stl_p = os.path.join(TMP, "shell.stl")
    with open(stl_p, "w") as f:
        f.write("solid s\n")
        pts = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]], float)
        for tri in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
            f.write("facet normal 0 0 0\nouter loop\n")
            for i in tri:
                f.write("vertex %g %g %g\n" % tuple(pts[i]))
            f.write("endloop\nendfacet\n")
        f.write("endsolid s\n")
    urdf_p = os.path.join(TMP, "bot.urdf")
    with open(urdf_p, "w") as f:
        f.write("""<robot name="bot"><link name="base"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01"
        izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial><collision><geometry><box size="0.2 0.2 0.1"/></geometry>
        </collision></link><link name="wheel"><inertial><mass value="0.1"/><inertia ixx="0.001" iyy="0.001"
        izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial><collision><geometry><cylinder radius="0.05" length="0.02"/>
        </geometry></collision></link><joint name="w1" type="continuous"><parent link="base"/><child link="wheel"/>
        <origin xyz="0 0.15 0"/><axis xyz="0 1 0"/></joint></robot>""")
    patch_dialogs([xml_p, stl_p, urdf_p])
    assert win.import_model() and isinstance(win.sim, G.BB8BalanceEnv)
    assert win.import_model() and isinstance(win.sim, G.BB8BalanceEnv) and "head_shell_import" in win.sim.xml
    assert win.import_model() and isinstance(win.sim, G.GenericSim)
    win.bind_imu.setCurrentText("base")
    win.bind_wheels[0].setCurrentText("w1")
    win.apply_bindings()
    assert isinstance(win.sim, G.GenericSim) and win.sim.has_imu and win.sim.n_motor == 1
    pump(app, 0.5)
    win._model_changed(1)

    # ---------------- first-batch features -----------------------------------------------------
    win._model_changed(1)
    # classical controller balances in the viewport (default policy source)
    win.set_policy("classical")
    win.reset_episode()
    assert wait_until(app, lambda: win.recorder.frames and win.recorder.frames[-1]["t"] > 3.0, 120)
    assert max(f["vals"]["tilt_deg"] for f in win.recorder.frames) < 10.0, "classical controller fell in the GUI"
    # menus
    titles = [a.text() for a in win.menuBar().actions()]
    assert {"&File", "&View", "&Tools", "&Help"} <= set(titles), titles
    # validation: invalid hidden layers are rejected and marked
    before = list(win.cfg.network.hidden_layers)
    win.hidden_edit.setText("64, abc")
    win.hidden_edit.editingFinished.emit()
    assert win.cfg.network.hidden_layers == before and "e5484d" in win.hidden_edit.styleSheet()
    # tooltips everywhere
    n_tips = sum(1 for w in win.cfg_tabs.findChildren(QtWidgets.QWidget) if w.toolTip())
    assert n_tips > 60, n_tips
    # presets save / open + reset tab
    preset = os.path.join(TMP, "preset.json")
    win.cfg.robot.zenith_angle_deg = 38.0
    win.cfg.save(preset)
    win.reset_sections(["robot"])
    assert abs(win.cfg.robot.zenith_angle_deg - 31.0) < 1e-9
    win.open_preset(preset)
    assert abs(win.cfg.robot.zenith_angle_deg - 38.0) < 1e-9
    # project files: the setup lives in the file, not on the PC
    proj = os.path.join(TMP, "projects", "slope_test.bb8proj")
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (proj, ""))
    win.cfg.robot.ball_radius_m = 0.26
    win.config_changed("live")
    assert win.project_dirty and win.windowTitle().startswith("preset *"), win.windowTitle()   # named after the opened preset
    assert win.save_project_as() and os.path.isfile(proj) and not win.project_dirty
    assert win.windowTitle().startswith("slope_test  -")
    win.reset_sections(["robot"])
    win.open_preset(proj)
    assert abs(win.cfg.robot.ball_radius_m - 0.26) < 1e-9 and win.project_path == proj
    from start_window import scan_sessions
    assert any(i.kind == "project" and i.path == proj for i in scan_sessions(win.cfg.workspace_dir, presets=[proj]))
    win.cfg.robot.ball_radius_m = 0.25
    win.save_project()
    # plugins: enable all examples -> scene, panel tab, controller entry
    win.cfg.plugins.enabled = ["wind_gusts.py", "slalom_course.py", "power_meter_panel.py", "sine_sweep_controller.py",
                               "heading_hold_reward.py"]
    win._refresh_plugins(rebuild=True)
    assert "obst_cone_0" in win.sim.xml
    assert any(win.right_tabs.tabText(i).endswith("Power meter") for i in range(win.right_tabs.count()))
    assert win.policy_combo.findData("plugin:Sine sweep") >= 0
    win.set_policy("plugin:Sine sweep")
    pump(app, 0.5)
    win.cfg.plugins.enabled = []
    win._refresh_plugins(rebuild=True)
    win.set_policy("classical")
    # verification dialog: prediction + compare + apply
    dlg = G.VerificationDialog(win)
    for i in range(dlg.list.count()):
        if dlg.list.item(i).data(QtCore.Qt.UserRole) == "spin_in_place":
            dlg.list.setCurrentRow(i)
    dlg.compute_prediction()
    dlg.inputs["head_yaw_rate_rads"].setValue(dlg.pred["head_yaw_rate_rads"] * 1.05)
    dlg.compare()
    assert dlg.result.item(0, 4).text() == "PASS"
    for i in range(dlg.list.count()):
        if dlg.list.item(i).data(QtCore.Qt.UserRole) == "measure_robot":
            dlg.list.setCurrentRow(i)
    dlg.inputs["head_mass_kg"].setValue(2.6)
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    dlg.apply()
    assert abs(win.cfg.robot.head_mass_kg - 2.6) < 1e-9
    dlg.close()
    # overlays, camera presets, screenshot, video
    for k, a in win.overlay_actions.items():
        a.setChecked(True)
    for name in G.CAMERA_PRESETS:
        G.apply_camera_preset(win.viewport, name)
    win.manual_push()
    pump(app, 0.5)
    win.screenshot()
    shots = [f for f in os.listdir(os.path.join(win.cfg.workspace_dir, "exports")) if f.startswith("screenshot_")]
    assert shots or win.viewport.error, "no screenshot written"
    patch_dialogs([os.path.join(TMP, "episode.mp4")])
    win.export_video()
    assert os.path.isfile(os.path.join(TMP, "episode.mp4")) or win.viewport.error
    # Jetson package
    win.export_jetson_package()
    assert any(f.startswith("bb8_jetson_package_") for f in os.listdir(TMP))

    # stepper bench: simulate, connect the fake Arduino, run on "hardware", compare, apply
    import subprocess
    win.model_combo.setCurrentIndex(3)
    win._model_changed(3)
    assert isinstance(win.sim, G.StepperBenchSim)
    bp = win.bench_panel
    bp.port.setCurrentText("/dev/does_not_exist")                 # plain-language error for a wrong port
    bp.toggle_connect()
    assert win.bench_link is None and SHOWN and SHOWN[-1].title == "Serial port not found", SHOWN[-1:]
    bp.mount.setCurrentIndex(bp.mount.findData("on_back"))     # stand it on its back, then turn it
    bp.rot[2].setValue(45)
    assert win.cfg.bench.mount == "on_back" and win.cfg.bench.rotate_z_deg == 45
    assert np.allclose(win.viewport.cam.lookat, win.sim.view_center) and win.sim.view_center[2] > 0.05
    bp._reset_rotation()
    assert win.cfg.bench.rotate_z_deg == 0 and bp.rot[2].value() == 0
    bp.profile.setCurrentIndex(bp.profile.findData("step"))
    bp.run_sim()
    assert bp.sim_trace is not None and bp.table.rowCount() > 5
    assert wait_until(app, lambda: len(win.recorder) > 20)
    pf = os.path.join(TMP, "fake_port")
    proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "tools", "fake_bench_arduino.py"), "--latency", "0.03", "--fast", "--port-file", pf],
                            stdout=subprocess.DEVNULL)
    assert wait_until(app, lambda: os.path.exists(pf) and open(pf).read().strip(), 20)
    bp.port.setCurrentText(open(pf).read().strip())
    bp.toggle_connect()
    assert win.bench_link is not None
    bp.run_hardware()
    assert wait_until(app, lambda: not bp.live_running, 60)
    assert bp.real_trace is not None and abs(bp.identified.get("latency_s", 0) - 0.03) < 0.011, bp.identified
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    bp.apply_identified()
    assert abs(win.cfg.bench.latency_s - 0.03) < 0.011
    bp.manual.setValue(50)          # manual speed goes to the (fake) hardware
    pump(app, 0.5)
    # train-this-bench section: simulate / compare the controllers, then run one closed loop on the (fake) bench
    bp.manual.setValue(0)
    rg = bp.rl_group
    rg.policy.setCurrentIndex(rg.policy.findData("ramp"))
    rg.simulate()
    assert "no stall" in rg.result.text(), rg.result.text()
    rg.compare()
    assert rg.table.rowCount() == 3 and rg.table.item(1, 1).text() == "0/8"
    assert "No trained" in rg.table.item(0, 2).text()           # nothing trained in this workspace yet
    win.cfg.bench_rl.episode_s = 1.5                            # short real-bench run (2 x episode)
    rg.run_hardware()
    assert wait_until(app, lambda: rg.hw_run is not None and not rg.hw_run.running and not rg.timer.isActive(), 40)
    assert rg.result.text().startswith("Real bench"), rg.result.text()
    win.cfg.bench_rl.episode_s = 8.0
    win._close_bench_link()
    proc.terminate()
    win._model_changed(1)

    # Arduino helpers: wiring diagram + sketch upload through a fake arduino-cli
    from hardware_widgets import UploadDialog, WiringDialog
    wd = WiringDialog(win, "robot")
    assert os.path.getsize(wd.diagram.save_png(os.path.join(TMP, "wiring.png"), 900)) > 10000
    if os.name != "nt":
        fake = os.path.join(TMP, "arduino-cli")
        with open(fake, "w") as f:
            f.write("#!/bin/sh\necho \"$@\" >> " + os.path.join(TMP, "cli_calls.txt") + "\n"
                    "if [ \"$1\" = board ]; then echo '{\"detected_ports\":[{\"matching_boards\":[{\"name\":"
                    "\"Arduino Uno\",\"fqbn\":\"arduino:avr:uno\"}],\"port\":{\"address\":\"/dev/ttyFAKE0\"}}]}'; fi\n")
        os.chmod(fake, 0o755)
        ud = UploadDialog(win, "/dev/ttyFAKE0")
        ud.cli = fake
        ud._update_cli()
        ud.port.setEditText("/dev/ttyFAKE0")
        ud.start_upload()
        assert wait_until(app, lambda: ud.success, 20), ud.out.toPlainText()
        calls = open(os.path.join(TMP, "cli_calls.txt")).read()
        assert "compile --upload -p /dev/ttyFAKE0 -b arduino:avr:uno" in calls and "core install arduino:avr" in calls
        ud.close()

    # 3D view failure help (no OpenGL in the offscreen test) + software rendering switch
    if win.viewport.error:
        assert win.viewport.fail_panel is not None and win.viewport.fail_panel.isVisible()
        assert "OpenGL" in win.viewport._fail_msg.text()
    import render_setup
    restarted = []
    G.render_setup.restart_app = lambda *a, **k: restarted.append(1) or True
    win.close = lambda: None                                     # the restart would close the window
    assert win.set_software_rendering(True) and restarted and render_setup.software_requested([])
    del win.close
    render_setup.set_software_preference(False)

    # Robot (Jetson) tab against the simulated robot on this PC: live data mirrored into 3D + plots
    rp = win.robot_panel
    rp.start_sim_robot()
    assert rp.link is not None and rp.link.hello.get("sim_only")
    rp.send_geometry()
    assert rp.start_run(rp.run_args(controller="classical", seconds=3.0))
    assert wait_until(app, lambda: not rp.running, 40)
    assert len(win.recorder) > 40 and rp.run_stats["max_tilt_deg"] < 8, (len(win.recorder), rp.run_stats)
    # bring-up wizard: open, mark the intro done, run a robot test step, progress saved
    import bringup_wizard as BW
    win.open_bringup_wizard()
    wz = win._wizard
    assert wz.list.count() == len(BW.STEPS)
    wz.btn_done.click()
    assert wz.status("start") == "done" and wz.list.currentRow() == 1
    wz.goto(wz._step_index("encoder_turns"))
    pump(app, 0.2)
    run_btn = [b for b in wz.findChildren(QtWidgets.QPushButton) if b.text().startswith("▶ Run on the robot")]
    orig_args = rp.run_args
    rp.run_args = lambda **kw: orig_args(**dict(kw, seconds=1.5))
    run_btn[0].click()
    assert wait_until(app, lambda: wz.status("encoder_turns") is not None, 40)
    assert "wheel1_turns" in wz.progress["encoder_turns"]["measured"]
    assert os.path.isfile(os.path.join(win.cfg.workspace_dir, "bringup_progress.json"))
    rp.run_args = orig_args
    wz.close()
    rp.disconnect()

    # the mouse wheel never changes a value (only typing / the arrows do)
    spin = next(w for o, at, w in win._bound if at == "ball_inertia_factor")
    v0 = spin.value()
    pos = QtCore.QPointF(spin.width() / 2, spin.height() / 2)
    ev = QtGui.QWheelEvent(pos, spin.mapToGlobal(pos), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                           QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(spin, ev)
    assert spin.value() == v0, "the wheel changed a value"
    # reward function drop-down: Lagrange shows its own group
    win.cfg_tabs.setCurrentIndex(3)
    lag = [g for g in win.cfg_tabs.widget(3).findChildren(QtWidgets.QGroupBox) if g.title() == "Lagrange reward"][0]
    combo = next(w for o, at, w in win._bound if at == "mode")
    combo.setCurrentIndex(combo.findData("lagrange"))
    assert win.cfg.episode.reward.mode == "lagrange" and lag.isVisibleTo(win)
    combo.setCurrentIndex(combo.findData("standard"))
    assert not lag.isVisibleTo(win)
    # inputs & outputs tab: one graph per input / output, filled while the 3D view runs
    win.set_mode("single")
    win.right_dock.show()
    win.right_tabs.setCurrentWidget(win.io_panel)
    if not win.sim_running:
        win.toggle_sim()
    assert wait_until(app, lambda: len(win.io_panel.buf) > 20, 20)
    win.toggle_sim()
    pump(app, 0.5)
    win.io_panel.refresh()
    assert len(win.io_panel.curves) == 23 and win.io_panel.curves[0].getData()[0] is not None, \
        (win.io_panel.isVisible(), len(win.io_panel.buf))

    # reward functions over time: every function, from the 3D view's timeline (robot first)
    import csv as _csv
    win.model_combo.setCurrentIndex(1)
    win._model_changed(1)
    win.set_mode("single")
    if not win.sim_running:
        win.toggle_sim()
    assert wait_until(app, lambda: len(win.recorder) > 20, 20)
    win.toggle_sim()
    patch_dialogs([os.path.join(TMP, "rewards_robot.csv")])
    win.export_rewards_csv()
    head = next(_csv.reader(open(os.path.join(TMP, "rewards_robot.csv"))))
    assert {"reward_standard", "reward_lagrange", "return_standard"} <= set(head), head
    # head only on a tilting board: own model, tab, controller; its reward CSV has both of its functions
    i = win.model_combo.findText("Head only on tilting board")
    win.model_combo.setCurrentIndex(i)
    win._model_changed(i)
    assert type(win.sim).__name__ == "HeadBoardEnv" and win.cfg_tabs.currentWidget() is win._head_tab
    win.toggle_sim()
    assert wait_until(app, lambda: len(win.recorder) > 30, 30)
    win.toggle_sim()
    assert "from the target" in win.viewport.overlay
    patch_dialogs([os.path.join(TMP, "rewards_head.csv")])
    win.export_rewards_csv()
    head = next(_csv.reader(open(os.path.join(TMP, "rewards_head.csv"))))
    assert {"reward_hold", "reward_climb", "hold.close", "climb.climb"} <= set(head), head
    # only the head model's tabs are shown; the card says whether this project has a trained network
    shown = [win.cfg_tabs.tabText(k) for k in range(win.cfg_tabs.count()) if win.cfg_tabs.isTabVisible(k)]
    assert shown == ["Robot", "Head test", "Inspector"], shown
    assert "Head only on tilting board" in win.left_dock.windowTitle()
    import json as _json
    import shutil as _sh
    from config_and_distributions import task_workspace as _tw
    from rl_onnx_cpp_engine import ensure_initial_policy as _eip
    old_proj = win.project_path
    win.project_path = os.path.join(TMP, "head_card.bb8proj")
    win.refresh_model_state()
    assert "NOT TRAINED" in win.model_card.state.text() or "NO MODEL" in win.model_card.state.text()
    sd = os.path.join(_tw(win.cfg), "sessions", "session_20261217_120000")
    os.makedirs(sd, exist_ok=True)
    _json.dump(win.cfg.to_dict(), open(os.path.join(sd, "config.json"), "w"))
    _sh.copy2(_eip(win.cfg, force=True), os.path.join(sd, "best_policy.onnx"))
    _json.dump({"project": win.project_path}, open(os.path.join(sd, "session.json"), "w"))
    win.refresh_model_state()
    assert "TRAINED MODEL IN THIS PROJECT" in win.model_card.state.text(), win.model_card.state.text()
    assert "settings you see now" in win.model_card.detail.text()
    win.model_card.simulate()
    assert win.head_panel.driver.currentData() == "best" and "TRAINED" in win.lbl_policy_badge.text()
    assert win.trained_model_path() == os.path.join(sd, "best_policy.onnx")
    if win.sim_running:
        win.toggle_sim()
    # verification: every driver works in the 3D view; 'no controller' frees the wheels; same board motion
    hp = win.head_panel
    for key in ("raw", "zero", "initial", "baseline", "best"):
        hp.driver.setCurrentIndex(hp.driver.findData(key))
        hp._driver_changed()
        assert win.sim.wheels_free == (key == "raw"), key
        win._head_step(win.sim)
    assert "motors off" not in win.lbl_policy_badge.text()
    hp.level.setValue(0.0)
    lvl0 = f"±{win.cfg.head_board.max_tilt_deg * win.cfg.head_board.curriculum_start_frac:.0f}°"
    assert abs(win.sim.difficulty) < 1e-9 and lvl0 in hp.level_lbl.text(), hp.level_lbl.text()
    hp.level.setValue(1.0)
    hp.same.setChecked(True)
    a0 = win.sim.ang.copy()
    for _ in range(20):
        win._head_step(win.sim)
    first = win.sim.ang.copy()
    win.rebuild_sim()
    for _ in range(20):
        win._head_step(win.sim)
    assert np.allclose(first, win.sim.ang) and np.allclose(a0, 0.0), (first, win.sim.ang)
    hp.same.setChecked(False)
    labels = [lb for lb, _c in hp.compare_runs()]
    assert labels[:4] == ["No controller (motors off, wheels free)", "Motors on, wheels held still",
                          "Hand-written controller", "Untrained network (0 steps)"], labels
    assert any(lb.startswith("Trained ") for lb in labels), labels
    hp.episodes.setValue(1)
    hp.compare()
    rows = hp.last_compare
    assert len(rows) == len(labels) and rows[0][1]["falls"] == 1, rows[0]
    hp.compare_dialog.save_csv(os.path.join(TMP, "compare.csv"))
    assert open(os.path.join(TMP, "compare.csv")).readline().startswith("controller,mean_survival_s")
    hp.compare_dialog.close()
    assert lvl0 in hp.curr_lbl.text(), hp.curr_lbl.text()
    win.project_path = old_proj
    win.head_panel.model_path = None
    win.model_combo.setCurrentIndex(1)
    win._model_changed(1)
    assert win.cfg.model_type == "bb8"
    assert not any(win.cfg_tabs.isTabVisible(k) for k in range(win.cfg_tabs.count())
                   if win.cfg_tabs.tabText(k) in ("Bench", "Head test"))

    # undo / redo of settings + changed-from-default markers
    spin = next(w for o, at, w in win._bound if at == "ball_inertia_factor")
    v0 = win.cfg.robot.ball_inertia_factor
    spin.setValue(v0 - 0.05)
    spin.setValue(v0 - 0.1)
    v1 = win.cfg.robot.ball_inertia_factor
    pump(app, 1.0)                                       # one burst = one undo step
    assert win.act_undo.isEnabled() and win._marker_target(spin).property("changed")
    assert any(p_ == "robot.ball_inertia_factor" for p_, _n, _d in win.changed_settings())
    win.undo_config()
    assert abs(win.cfg.robot.ball_inertia_factor - v0) < 1e-9 and win.act_redo.isEnabled()
    win.redo_config()
    assert abs(win.cfg.robot.ball_inertia_factor - v1) < 1e-9 and abs(v1 - (v0 - 0.1)) < 1e-6
    win.show_changed_settings().close()
    win.undo_config()

    # training queue: queue the current settings, the dialog lists it
    from training_queue import TrainingQueue
    win.train_queue = TrainingQueue(os.path.join(TMP, "queue_ws"))
    win.add_to_queue()
    assert len(win.train_queue.waiting()) == 1 and win.btn_queue.text() == "Queue (1)…"
    qd = win.open_queue()
    assert qd.table.rowCount() == 1 and qd.btn_run.isEnabled()
    qd.close()

    # robot log vs simulator (with a log made by the simulator)
    rd = win.open_replay()
    rd._demo_log()
    rd.run()
    # (accuracy is checked in test_smoke; this config has 3-4 steps of latency and the robot falls late in the log)
    assert rd.result is not None and rd.result.segments and rd.btn_gap.isEnabled(), rd.status.text()
    rd.close()

    # headless + ESC factory reset
    win.set_mode("headless")
    pump(app, 0.3)
    win.zenith_slider.setValue(350)
    pump(app, 0.4)
    win.emergency_reset()
    assert abs(win.cfg.robot.zenith_angle_deg - 31.0) < 1e-9 and not win.trainer.running
    pump(app, 0.5)
    win.grab().save(os.path.join(TMP, "final.png"))
    win.close()
    G.shutdown_qt(app, win)
    print("GUI exercise OK ->", TMP)


if __name__ == "__main__":
    main()
