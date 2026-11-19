"""3D rendering backend selection and diagnostics.

The viewport renders with ``mujoco.Renderer`` (an off-screen OpenGL context: GLFW/WGL on Windows,
GLFW, EGL or OSMesa on Linux). When the graphics driver cannot provide OpenGL - Remote Desktop,
virtual machines, very old GPUs, missing drivers - the user can switch to *software rendering*:

* Windows: Mesa's software OpenGL (``opengl32sw.dll``, shipped with PySide6) is copied to a private
  folder as ``opengl32.dll`` and loaded before the first GL context. Windows then hands that already
  loaded module to GLFW instead of the driver's ``opengl32.dll``.
* Linux: ``MUJOCO_GL=osmesa`` when libOSMesa is installed, otherwise Mesa's llvmpipe through
  ``LIBGL_ALWAYS_SOFTWARE=1``.

The choice is stored in QSettings (``render/software``) and must be applied *before* ``import mujoco``
(MUJOCO_GL is read at import time), so switching restarts the app.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import shutil
import sys
from typing import Dict, List, Optional

ORG, APP = "BB8RLSuite", "Studio"
KEY = "render/software"
STATE: Dict[str, str] = {"mode": "hardware", "detail": ""}


def software_requested(argv: Optional[List[str]] = None) -> bool:
    argv = sys.argv if argv is None else argv
    if "--software-gl" in argv or os.environ.get("BB8_SOFTWARE_GL") == "1":
        return True
    if "--hardware-gl" in argv:
        return False
    try:
        from PySide6 import QtCore
        v = QtCore.QSettings(ORG, APP).value(KEY, False)
        return str(v).lower() in ("true", "1")
    except Exception:
        return False


def set_software_preference(on: bool) -> None:
    from PySide6 import QtCore
    s = QtCore.QSettings(ORG, APP)
    s.setValue(KEY, bool(on))
    s.sync()


def _windows_mesa() -> Optional[str]:
    try:
        import PySide6
        src = os.path.join(os.path.dirname(PySide6.__file__), "opengl32sw.dll")
    except Exception:
        return None
    if not os.path.exists(src):
        return None
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    dst_dir = os.path.join(base, "BB8RLSuite", "mesa")
    dst = os.path.join(dst_dir, "opengl32.dll")
    try:
        os.makedirs(dst_dir, exist_ok=True)
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
            shutil.copyfile(src, dst)
        ctypes.WinDLL(dst)            # same module name as the system DLL -> GLFW gets this one
        return dst
    except Exception:
        return None


def apply(argv: Optional[List[str]] = None) -> Dict[str, str]:
    """Call before ``import mujoco``. Returns the chosen mode for the About / diagnostics box."""
    if not software_requested(argv):
        STATE.update(mode="hardware", detail=os.environ.get("MUJOCO_GL", "default"))
        return STATE
    try:
        from PySide6 import QtCore
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseSoftwareOpenGL, True)
    except Exception:
        pass
    system = platform.system()
    if system == "Windows":
        dll = _windows_mesa()
        STATE.update(mode="software" if dll else "software-unavailable",
                     detail=dll or "opengl32sw.dll not found next to PySide6")
    elif system == "Linux":
        if ctypes.util.find_library("OSMesa"):
            os.environ["MUJOCO_GL"] = "osmesa"
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            STATE.update(mode="software", detail="OSMesa")
        else:
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
            STATE.update(mode="software", detail="Mesa llvmpipe (LIBGL_ALWAYS_SOFTWARE)")
    else:
        STATE.update(mode="software-unavailable", detail=f"not supported on {system}")
    return STATE


def environment_hints() -> List[str]:
    """Likely reasons the 3D view failed on this machine."""
    hints = []
    system = platform.system()
    if system == "Windows":
        try:
            if ctypes.windll.user32.GetSystemMetrics(0x1000):    # SM_REMOTESESSION
                hints.append("This is a Remote Desktop session - Windows gives remote sessions only basic "
                             "OpenGL. Software rendering usually fixes this.")
        except Exception:
            pass
    elif system == "Linux":
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            hints.append("No display is available (headless machine / SSH session). Software rendering "
                         "(OSMesa) works without a display.")
        if os.environ.get("SSH_CONNECTION"):
            hints.append("The app runs over SSH; OpenGL forwarding over SSH rarely works.")
    if STATE["mode"].startswith("software"):
        hints.append("Software rendering is already on and still failed: " + STATE["detail"] + ". Install / update "
                     "the graphics driver (or on Linux: sudo apt install libosmesa6).")
    else:
        hints.append("The graphics driver may be missing or too old (OpenGL 1.5+ is needed). Update it from the "
                     "GPU vendor's website.")
    return hints


def restart_app(extra_args: Optional[List[str]] = None) -> bool:
    """Start a new instance with the same arguments; the caller then quits."""
    from PySide6 import QtCore
    args = [a for a in sys.argv[1:] if a not in ("--software-gl", "--hardware-gl")] + list(extra_args or [])
    if not getattr(sys, "frozen", False):
        args = [os.path.abspath(sys.argv[0])] + args
    ok = QtCore.QProcess.startDetached(sys.executable, args)
    return ok[0] if isinstance(ok, tuple) else bool(ok)
