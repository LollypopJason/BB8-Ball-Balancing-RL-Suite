# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for "BB-8 RL Suite & Deployment Studio".
# Used by build_exe.bat (Windows); works unchanged on Linux/macOS:  pyinstaller --noconfirm bb8_studio.spec
#
# Environment switches (set by build_exe.bat):
#   BB8_ONEFILE=1   single self-extracting .exe (slower start-up: torch is unpacked to %TEMP% each launch)
#   BB8_CONSOLE=1   keep a console window (shows logs / tracebacks - useful for debugging)
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ONEFILE = os.environ.get("BB8_ONEFILE", "0") == "1"
CONSOLE = os.environ.get("BB8_CONSOLE", "0") == "1"
NAME = "BB8_RL_Studio"

datas, binaries, hiddenimports = [], [], []
# packages with native plugins / data files that static analysis misses
for pkg in ("mujoco", "glfw", "onnxruntime", "stable_baselines3", "imageio_ffmpeg"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h
# pyqtgraph loads its Qt-binding templates dynamically; skip examples (they start a Qt app), jupyter & opengl
datas += collect_data_files("pyqtgraph", excludes=["**/examples/**"])
hiddenimports += collect_submodules(
    "pyqtgraph", filter=lambda m: not m.startswith(("pyqtgraph.examples", "pyqtgraph.jupyter", "pyqtgraph.opengl")))
# PyOpenGL picks its platform backend (WGL / GLX / EGL / OSMesa) at runtime
hiddenimports += collect_submodules("OpenGL", filter=lambda m: m.startswith(("OpenGL.platform", "OpenGL.raw.GL",
                                                                             "OpenGL.raw.WGL", "OpenGL.raw.GLX",
                                                                             "OpenGL.raw.EGL", "OpenGL.raw.osmesa",
                                                                             "OpenGL.arrays", "OpenGL.GL")))
hiddenimports += collect_submodules("onnx", filter=lambda m: not m.startswith(("onnx.backend.test", "onnx.reference")))
hiddenimports += ["config_and_distributions", "mjcf_generator", "bb8_gym_env", "rl_onnx_cpp_engine",
                  "classical_controller", "deployment_package", "gui_addons", "plugins", "verification_examples",
                  "stepper_bench", "bench_panel", "serial", "serial.tools.list_ports",
                  "friendly_errors", "render_setup", "arduino_tools", "hardware_widgets", "robot_link",
                  "robot_panel", "bringup_wizard", "setup_wizard", "bench_rl_env", "bench_rl_panel", "bench_c_export",
                  "imageio", "imageio.v2", "imageio.plugins.ffmpeg", "imageio.plugins.pillow", "PIL",
                  "psutil", "stable_baselines3.ppo", "stable_baselines3.sac",
                  "stable_baselines3.common.vec_env.subproc_vec_env"]
# Mesa software OpenGL for View -> "Use software rendering" (render_setup.py looks next to PySide6)
try:
    import PySide6
    _sw = os.path.join(os.path.dirname(PySide6.__file__), "opengl32sw.dll")
    if os.path.isfile(_sw):
        binaries += [(_sw, "PySide6")]
except ImportError:
    pass
datas += [("deployment_jetson", "deployment_jetson"), ("plugins", "plugins"), ("classical_controller.py", "."),
          ("diy_ppo", "diy_ppo"), ("bench_rl_env.py", "."), ("stepper_bench.py", "."),
          ("config_and_distributions.py", "."),
          ("README.md", "."), ("VERIFICATION.md", "."), ("requirements.txt", ".")]

a = Analysis(
    ["main_gui.py"],
    pathex=[SPECPATH],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "PyQt5", "PyQt6", "PySide2",
              "tensorboard", "triton", "torch.utils.tensorboard", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name=NAME, console=CONSOLE, upx=False,
              runtime_tmpdir=None)
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=NAME, console=CONSOLE, upx=False)
    coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
