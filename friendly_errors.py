"""Plain-language error messages.

``explain(error, context)`` turns an exception (or a traceback text from a worker process) into a short
title, a one-sentence explanation and concrete things to try. The full technical error is kept as
``details`` for the Log tab and the "Show Details" button. ``show_error`` is the Qt dialog used across
the app; ``install_excepthook`` routes unexpected errors to the same dialog instead of a silent crash.

The rules are ordered: the first match wins. Each rule sees the exception type name and the message
(lower case), so it also works on errors that arrive as text from a training worker or the Jetson.
"""
from __future__ import annotations

import errno
import re
import sys
import traceback
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union


@dataclass
class Friendly:
    title: str
    message: str
    hints: List[str] = field(default_factory=list)
    details: str = ""

    def text(self) -> str:
        out = self.message
        if self.hints:
            out += "\n\nWhat to try:\n" + "\n".join(f"  • {h}" for h in self.hints)
        return out


def _last_line(trace: str) -> str:
    lines = [ln for ln in trace.strip().splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


def _split(error: Union[BaseException, str]):
    """-> (type name, message, details)."""
    if isinstance(error, BaseException):
        details = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        return type(error).__name__, str(error), details
    text = str(error)
    last = _last_line(text)
    m = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit|Warning)):\s*(.*)$", last)
    if m:
        return m.group(1).split(".")[-1], m.group(2), text
    return "", last or text, text


def _errno(error) -> Optional[int]:
    e = error
    while e is not None:
        if isinstance(e, OSError) and e.errno:
            return e.errno
        e = e.__cause__ or e.__context__
    return None


# rule: (predicate(type, msg_lower, error) -> bool, builder(type, msg, error) -> Friendly)
_RULES: List[tuple] = []


def rule(pred: Callable):
    def deco(fn):
        _RULES.append((pred, fn))
        return fn
    return deco


def _has(msg: str, *words: str) -> bool:
    return any(w in msg for w in words)


# ---------------------------------------------------------------- serial / Arduino
@rule(lambda t, m, e: _has(m, "could not open port", "serialexception") and
      _has(m, "permission", "access is denied", "resource busy", "in use"))
def _port_busy(t, msg, e):
    return Friendly("Serial port is busy",
                    "The Arduino's port is already open in another program, or you are not allowed to use it.",
                    ["Close the Arduino IDE Serial Monitor / Serial Plotter and any other terminal program.",
                     "Unplug the USB cable, plug it back in and press Refresh.",
                     "Linux: add yourself to the 'dialout' group (sudo usermod -aG dialout $USER), then log out "
                     "and back in."])


@rule(lambda t, m, e: _has(m, "could not open port") or
      (t in ("SerialException", "FileNotFoundError") and bool(re.search(r"/dev/tty|/dev/cu\.|\bcom\d+", m))))
def _port_missing(t, msg, e):
    return Friendly("Serial port not found",
                    "The selected port does not exist (any more). The Arduino is probably unplugged or got a "
                    "different port name.",
                    ["Check the USB cable (some cables only charge and carry no data).",
                     "Press 'Auto-detect' to find the Arduino again.",
                     "Windows: the port name (COM3, COM4, ...) is shown in Device Manager under 'Ports'."])


@rule(lambda t, m, e: "no answer from the bench sketch" in m)
def _no_sketch(t, msg, e):
    return Friendly("Arduino is not answering",
                    "The port opened, but the bench sketch did not reply. Either the sketch is not uploaded, "
                    "another sketch is running, or this is not the Arduino's port.",
                    ["Press 'Upload sketch' (or upload arduino_stepper_bench.ino with the Arduino IDE).",
                     "Make sure the Serial Monitor is closed.",
                     "Try the other ports in the list, or press 'Auto-detect'."])


@rule(lambda t, m, e: "arduino-cli" in m and _has(m, "not found", "no such file", "cannot find"))
def _no_cli(t, msg, e):
    return Friendly("Arduino tools not found",
                    "Uploading needs the 'arduino-cli' program, and it was not found.",
                    ["Press 'Upload sketch' again and choose 'Download Arduino tools' (about 30 MB, one time).",
                     "Or install the Arduino IDE 2 - the app uses the arduino-cli inside it.",
                     "Or open deployment_jetson/arduino_stepper_bench/ in the Arduino IDE and press Upload."])


# ---------------------------------------------------------------- Jetson network
@rule(lambda t, m, e: _has(m, "bad token", "unauthorized", "authentication failed"))
def _bad_token(t, msg, e):
    return Friendly("Wrong access key",
                    "The Jetson agent refused the connection because the access key does not match.",
                    ["Copy the key printed by the agent when it starts (or from ~/bb8_robot/agent_token.txt on "
                     "the Jetson) into the 'Access key' field.",
                     "Exporting a new Jetson package creates a new key - install that package on the robot."])


@rule(lambda t, m, e: t == "ConnectionRefusedError" or _errno(e) in (errno.ECONNREFUSED, 10061) or
      _has(m, "connection refused", "actively refused"))
def _refused(t, msg, e):
    return Friendly("The robot agent is not running",
                    "The Jetson was reached, but nothing is listening on that port.",
                    ["On the Jetson run:  python3 ~/bb8_robot/jetson_agent.py  (or install the service, see "
                     "DEPLOY.md).",
                     "Check the port number (default 8765)."])


@rule(lambda t, m, e: t == "gaierror" or _has(m, "name or service not known", "getaddrinfo failed",
                                               "nodename nor servname"))
def _bad_host(t, msg, e):
    return Friendly("Robot address not found",
                    "The host name could not be resolved on this network.",
                    ["Use the Jetson's IP address instead (on the Jetson: hostname -I).",
                     "Make sure the PC and the Jetson are on the same network."])


@rule(lambda t, m, e: t in ("timeout", "TimeoutError", "ConnectionTimeoutError") and not _has(m, "bench") or
      _errno(e) in (errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ETIMEDOUT, 10060, 10065, 10051) or
      _has(m, "no route to host", "network is unreachable", "timed out"))
def _unreachable(t, msg, e):
    return Friendly("Cannot reach the robot",
                    "No answer from that address in time.",
                    ["Check that the Jetson is powered and on the same Wi-Fi / network as this PC.",
                     "Check the IP address (on the Jetson: hostname -I).",
                     "A firewall on the Jetson may block the port: sudo ufw allow 8765/tcp"])


@rule(lambda t, m, e: t in ("ConnectionResetError", "BrokenPipeError", "ConnectionAbortedError") or
      _has(m, "connection reset", "broken pipe", "connection closed"))
def _dropped(t, msg, e):
    return Friendly("Connection lost",
                    "The connection dropped while talking to the device.",
                    ["Check Wi-Fi / the USB cable and connect again.",
                     "If the robot was running, it stops on its own when the PC disconnects."])


# ---------------------------------------------------------------- models / policies
@rule(lambda t, m, e: "xml error" in m or "xml parse" in m or t == "ParseError")
def _xml(t, msg, e):
    where = re.search(r"line (\d+)", msg)
    elem = re.search(r"[Ee]lement '?(\w+)'?", msg)
    loc = (f" (line {where.group(1)}" + (f", element <{elem.group(1)}>" if elem else "") + ")") if where else ""
    return Friendly("Robot model file is invalid",
                    f"MuJoCo could not read the model{loc}: {_last_line(msg)[:200]}",
                    ["Undo the last change in the XML editor, or reload the model.",
                     "Check for a missing closing tag, a typo in an attribute name or a wrong number of values."])


@rule(lambda t, m, e: bool(re.search(r"\bnan\b|\binf\b|badqacc|simulation is unstable|unstable simulation", m)))
def _unstable(t, msg, e):
    return Friendly("Physics became unstable",
                    "The simulation produced invalid numbers (usually too large forces or a too large time step).",
                    ["Press Reset Episode.",
                     "Lower the physics timestep (Terrain & Pushes -> Robot) or the motor gains you changed.",
                     "Undo extreme values in the randomization ranges."])


@rule(lambda t, m, e: _has(m, "invalid_argument", "got invalid dimensions", "input size", "size mismatch",
                           "shape mismatch", "observation size"))
def _policy_shape(t, msg, e):
    return Friendly("Policy does not fit this robot",
                    "The selected policy file was made for a different observation / action layout.",
                    ["Pick a policy trained with the current settings, or train a new one.",
                     "Settings like 'observation history' or masked sensors change the layout."])


# ---------------------------------------------------------------- system
@rule(lambda t, m, e: t == "MemoryError" or _has(m, "out of memory", "can't allocate", "cannot allocate memory"))
def _oom(t, msg, e):
    return Friendly("Out of memory",
                    "The computer ran out of RAM (or GPU memory).",
                    ["Use fewer parallel agents (top bar) or lower the RAM ceiling.",
                     "Lower the batch size / number of steps per update (Network & Training).",
                     "Close other large programs."])


@rule(lambda t, m, e: _errno(e) == errno.ENOSPC or "no space left" in m)
def _disk_full(t, msg, e):
    return Friendly("Disk is full",
                    "There is no free space left to write the file.",
                    ["Delete old runs in the workspace folder (File -> Open workspace folder).",
                     "Choose another folder or drive."])


@rule(lambda t, m, e: t == "PermissionError" or _errno(e) in (errno.EACCES, errno.EPERM))
def _perm(t, msg, e):
    path = getattr(e, "filename", None) if isinstance(e, BaseException) else None
    return Friendly("No permission",
                    f"The app is not allowed to use {path or 'that file or folder'}.",
                    ["Close the file if it is open in another program (e.g. a CSV in Excel).",
                     "Choose a folder in your user directory (Documents, Desktop).",
                     "Do not save inside 'Program Files'."])


@rule(lambda t, m, e: t == "FileNotFoundError" or "no such file or directory" in m)
def _missing(t, msg, e):
    path = getattr(e, "filename", None) if isinstance(e, BaseException) else None
    return Friendly("File not found",
                    f"{path or 'A needed file'} does not exist (any more).",
                    ["It may have been moved, renamed or deleted - choose it again."])


@rule(lambda t, m, e: t == "JSONDecodeError" or "expecting value" in m or "invalid json" in m)
def _json(t, msg, e):
    return Friendly("File is damaged or not a settings file",
                    "The file could not be read as JSON.",
                    ["Pick a preset / policy .json that this app saved.",
                     "If you edited it by hand, check for a missing comma or quote."])


@rule(lambda t, m, e: t in ("ModuleNotFoundError", "ImportError"))
def _module(t, msg, e):
    mod = re.search(r"No module named '([^']+)'", msg)
    name = mod.group(1).split(".")[0] if mod else "a package"
    return Friendly("A Python package is missing",
                    f"'{name}' is not installed.",
                    ["Run:  pip install -r requirements.txt", "Or use the packaged .exe, which includes everything."])


@rule(lambda t, m, e: "ffmpeg" in m)
def _ffmpeg(t, msg, e):
    return Friendly("Video encoder missing",
                    "MP4 export needs ffmpeg, which was not found.",
                    ["Run: pip install imageio-ffmpeg", "Or save as .gif instead."])


@rule(lambda t, m, e: _has(m, "gladloadgl", "opengl", "glfw", "mjr_makecontext", "could not create gl context",
                           "eglerror", "osmesa"))
def _gl(t, msg, e):
    return Friendly("3D graphics are not available",
                    "This computer did not provide a working OpenGL context for the 3D view.",
                    ["Use View -> Use software rendering (restarts the app).",
                     "Update the graphics driver.",
                     "On Remote Desktop / virtual machines software rendering is usually required."])


@rule(lambda t, m, e: _has(m, "worker", "child process", "process died", "eoferror") or t == "EOFError")
def _worker(t, msg, e):
    return Friendly("Training worker stopped unexpectedly",
                    "The background training process ended without saying why - most often it ran out of memory "
                    "or was closed by the system.",
                    ["Use fewer parallel agents / a lower RAM ceiling and start again.",
                     "The last saved checkpoint is still in the run folder; you can continue from it."])


def explain(error: Union[BaseException, str], context: str = "") -> Friendly:
    """Map an exception or traceback text to a plain-language message."""
    tname, msg, details = _split(error)
    low = f"{tname} {msg}".lower()
    for pred, build in _RULES:
        try:
            ok = pred(tname, low, error)
        except Exception:
            ok = False
        if ok:
            f = build(tname, msg, error)
            break
    else:
        what = f" while {context}" if context else ""
        f = Friendly("Something went wrong", f"An unexpected error happened{what}: {msg or tname}",
                     ["Try again. If it keeps happening, the details below show exactly where it failed "
                      "(Log tab, or 'Show Details')."])
    f.details = details or f"{tname}: {msg}"
    return f


def show_error(parent, error: Union[BaseException, str], context: str = "",
               log: Optional[Callable[[str], None]] = None) -> Friendly:
    """Plain-language error dialog with the technical details behind 'Show Details...'."""
    f = explain(error, context)
    if log is not None:
        log(f"ERROR{' (' + context + ')' if context else ''}: {f.title} - {f.message}\n{f.details}".rstrip())
    try:
        from PySide6 import QtWidgets
        box = QtWidgets.QMessageBox(parent)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle(f.title)
        box.setText(f"<b>{f.title}</b><br>{_html(f.message)}")
        if f.hints:
            box.setInformativeText("What to try:<ul>" + "".join(f"<li>{_html(h)}</li>" for h in f.hints) + "</ul>")
        box.setDetailedText(f.details)
        box.setStandardButtons(QtWidgets.QMessageBox.Ok)
        _ACTIVE.append(box)
        box.finished.connect(lambda *_: _ACTIVE.remove(box) if box in _ACTIVE else None)
        if _MODAL:
            box.exec()
        else:
            box.open()
    except Exception:
        print(f.text(), file=sys.stderr)
    return f


_ACTIVE: list = []
_MODAL = True          # tests switch this off so dialogs never block


def _html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def install_excepthook(parent_getter: Callable[[], object], log: Optional[Callable[[str], None]] = None):
    """Show unexpected exceptions from Qt slots as a friendly dialog instead of crashing / printing only."""
    import threading

    def hook(et, ev, tb):
        if issubclass(et, KeyboardInterrupt):
            sys.__excepthook__(et, ev, tb)
            return
        ev.__traceback__ = tb
        try:
            show_error(parent_getter(), ev, "", log)
        except Exception:
            sys.__excepthook__(et, ev, tb)

    def thook(args):
        if log is not None and args.exc_type is not SystemExit:
            log("ERROR in background thread:\n" + "".join(
                traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))

    sys.excepthook = hook
    threading.excepthook = thook
