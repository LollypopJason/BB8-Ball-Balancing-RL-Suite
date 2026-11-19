"""Arduino helpers: find the board's serial port and upload the bench sketch with arduino-cli.

No Qt in here so it can be tested and reused from the command line:

    python arduino_tools.py ports              # list serial ports, Arduinos first
    python arduino_tools.py find-cli           # where is arduino-cli?
    python arduino_tools.py upload [PORT] [FQBN]

arduino-cli is looked for (in this order) next to the app (``tools/arduino-cli``), in the per-user download
folder, on PATH and inside an installed Arduino IDE 2. ``download_cli`` fetches the official release from
downloads.arduino.cc when none is found (about 30 MB, only after the user agreed in the app).
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SKETCH_DIR = os.path.join(HERE, "deployment_jetson", "arduino_stepper_bench")
CLI_VERSION = "1.1.1"

# USB vendor:product ids of Arduino boards and the usual clone USB-serial chips
KNOWN_USB = {
    (0x2341, 0x0043): ("Arduino Uno", "arduino:avr:uno"),
    (0x2341, 0x0001): ("Arduino Uno", "arduino:avr:uno"),
    (0x2A03, 0x0043): ("Arduino Uno", "arduino:avr:uno"),
    (0x2341, 0x0243): ("Arduino Uno", "arduino:avr:uno"),
    (0x2341, 0x8057): ("Arduino Nano 33 IoT", "arduino:samd:nano_33_iot"),
    (0x2341, 0x0057): ("Arduino Nano 33 IoT (bootloader)", "arduino:samd:nano_33_iot"),
    (0x2341, 0x0058): ("Arduino Nano Every", "arduino:megaavr:nona4809"),
    (0x2341, 0x0042): ("Arduino Mega 2560", "arduino:avr:mega"),
    (0x2341, 0x0010): ("Arduino Mega 2560", "arduino:avr:mega"),
}
CLONE_CHIPS = {0x1A86: "CH340 (Nano / Uno clone)", 0x0403: "FTDI (Nano / older Arduino)",
               0x10C4: "CP210x USB-serial", 0x2341: "Arduino", 0x2A03: "Arduino"}

BOARDS = [  # choices offered when the board cannot be identified (clones)
    ("Arduino Nano (ATmega328P)", "arduino:avr:nano"),
    ("Arduino Nano, old bootloader (most clones)", "arduino:avr:nano:cpu=atmega328old"),
    ("Arduino Uno", "arduino:avr:uno"),
    ("Arduino Nano 33 IoT", "arduino:samd:nano_33_iot"),
]


@dataclass
class PortInfo:
    device: str
    description: str
    vid: Optional[int] = None
    pid: Optional[int] = None
    board: str = ""            # identified board name
    fqbn: str = ""             # identified board id for arduino-cli
    score: int = 0             # 2 = genuine Arduino, 1 = typical clone chip, 0 = other

    @property
    def label(self) -> str:
        what = self.board or CLONE_CHIPS.get(self.vid or -1, "") or self.description or "serial port"
        return f"{self.device}  -  {what}"


def list_serial_ports() -> List[PortInfo]:
    """All serial ports, likely Arduinos first."""
    try:
        from serial.tools import list_ports
        raw = list(list_ports.comports())
    except Exception:
        return []
    out = []
    for p in raw:
        vid, pid = getattr(p, "vid", None), getattr(p, "pid", None)
        info = PortInfo(p.device, p.description or "", vid, pid)
        if (vid, pid) in KNOWN_USB:
            info.board, info.fqbn = KNOWN_USB[(vid, pid)]
            info.score = 2
        elif vid in (0x2341, 0x2A03):
            info.board, info.score = "Arduino", 2
        elif vid in CLONE_CHIPS:
            info.score = 1
        elif "arduino" in (p.description or "").lower():
            info.score = 2
        out.append(info)
    # Linux / macOS: hide the dozens of legacy /dev/ttyS* ports unless nothing else exists
    real = [p for p in out if not p.device.startswith("/dev/ttyS")]
    out = real or out
    return sorted(out, key=lambda p: (-p.score, p.device))


def likely_arduino_ports() -> List[PortInfo]:
    return [p for p in list_serial_ports() if p.score > 0]


def auto_connect(connect: Callable[[str], object], ports: Optional[Iterable[str]] = None,
                 log: Callable[[str], None] = print):
    """Try ``connect(port)`` on the likely ports (then all) and return (port, link) of the first that answers."""
    cand = list(ports) if ports is not None else [p.device for p in likely_arduino_ports()]
    if ports is None:
        cand += [p.device for p in list_serial_ports() if p.device not in cand]
    errors = []
    for dev in cand:
        try:
            log(f"Trying {dev} ...")
            return dev, connect(dev)
        except Exception as e:  # noqa: PERF203 - try the next port
            errors.append(f"{dev}: {e}")
    raise TimeoutError("no answer from the bench sketch on any port"
                       + (" (" + "; ".join(errors) + ")" if errors else " - no serial ports found"))


# --------------------------------------------------------------------------- arduino-cli
def _exe(name: str) -> str:
    return name + (".exe" if platform.system() == "Windows" else "")


def user_tools_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "BB8RLSuite", "arduino-cli")


def find_cli() -> Optional[str]:
    names = [_exe("arduino-cli")]
    app_dir = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else HERE
    cands = [os.path.join(app_dir, "tools", "arduino-cli", n) for n in names]
    cands += [os.path.join(user_tools_dir(), n) for n in names]
    found = shutil.which("arduino-cli")
    if found:
        cands.append(found)
    ide = []
    if platform.system() == "Windows":
        for root in (os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", "")):
            ide.append(os.path.join(root, "Programs", "Arduino IDE", "resources", "app", "lib", "backend",
                                    "resources", "arduino-cli.exe"))
            ide.append(os.path.join(root, "Arduino IDE", "resources", "app", "lib", "backend", "resources",
                                    "arduino-cli.exe"))
    elif platform.system() == "Darwin":
        ide.append("/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli")
    else:
        ide += [os.path.expanduser("~/arduino-ide/resources/app/lib/backend/resources/arduino-cli"),
                "/opt/arduino-ide/resources/app/lib/backend/resources/arduino-cli"]
    for c in cands + ide:
        if c and os.path.isfile(c):
            return c
    return None


def cli_download_url() -> str:
    system, machine = platform.system(), platform.machine().lower()
    if system == "Windows":
        return f"https://downloads.arduino.cc/arduino-cli/arduino-cli_{CLI_VERSION}_Windows_64bit.zip"
    if system == "Darwin":
        arch = "ARM64" if machine in ("arm64", "aarch64") else "64bit"
        return f"https://downloads.arduino.cc/arduino-cli/arduino-cli_{CLI_VERSION}_macOS_{arch}.tar.gz"
    arch = "ARM64" if machine in ("arm64", "aarch64") else ("ARMv7" if machine.startswith("armv7") else "64bit")
    return f"https://downloads.arduino.cc/arduino-cli/arduino-cli_{CLI_VERSION}_Linux_{arch}.tar.gz"


def download_cli(progress: Callable[[int, int], None] = lambda done, total: None) -> str:
    """Download and unpack the official arduino-cli release into the per-user tools folder."""
    import tarfile
    import tempfile
    import urllib.request
    import zipfile
    url = cli_download_url()
    dst = user_tools_dir()
    os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(url))
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(done, total)
    want = _exe("arduino-cli")
    if tmp.endswith(".zip"):
        with zipfile.ZipFile(tmp) as z:
            member = next(n for n in z.namelist() if os.path.basename(n) == want)
            with z.open(member) as src, open(os.path.join(dst, want), "wb") as out:
                shutil.copyfileobj(src, out)
    else:
        with tarfile.open(tmp) as t:
            member = next(m for m in t.getmembers() if os.path.basename(m.name) == want and m.isfile())
            with t.extractfile(member) as src, open(os.path.join(dst, want), "wb") as out:
                shutil.copyfileobj(src, out)
    path = os.path.join(dst, want)
    os.chmod(path, 0o755)
    return path


def detect_board(cli: str, port: str) -> Dict[str, str]:
    """Ask arduino-cli which board sits on ``port`` -> {"name", "fqbn"} (empty for unidentified clones)."""
    try:
        out = subprocess.run([cli, "board", "list", "--format", "json"], capture_output=True, text=True,
                             timeout=30).stdout
        data = json.loads(out or "[]")
    except Exception:
        return {}
    entries = data.get("detected_ports", []) if isinstance(data, dict) else data
    for e in entries:
        p = e.get("port", e)
        if p.get("address") == port or p.get("label") == port:
            boards = e.get("matching_boards") or e.get("boards") or []
            if boards:
                return {"name": boards[0].get("name", ""), "fqbn": boards[0].get("fqbn", "")}
    for p in list_serial_ports():
        if p.device == port and p.fqbn:
            return {"name": p.board, "fqbn": p.fqbn}
    return {}


def upload_commands(cli: str, port: str, fqbn: str, sketch_dir: str = SKETCH_DIR) -> List[List[str]]:
    """The arduino-cli calls that install the board package (once) and compile + upload the sketch."""
    core = ":".join(fqbn.split(":")[:2])
    return [[cli, "core", "update-index"],
            [cli, "core", "install", core],
            [cli, "compile", "--upload", "-p", port, "-b", fqbn, sketch_dir]]


def sketch_dir() -> str:
    """Bench sketch folder (next to the .exe when packaged)."""
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
        p = os.path.join(base, "deployment_jetson", "arduino_stepper_bench")
        if os.path.isdir(p):
            return p
    return SKETCH_DIR


def upload(port: str, fqbn: str, log: Callable[[str], None] = print, cli: Optional[str] = None) -> None:
    """Blocking upload (command line use). The GUI runs the same commands through QProcess."""
    cli = cli or find_cli()
    if not cli:
        raise FileNotFoundError("arduino-cli not found")
    for cmd in upload_commands(cli, port, fqbn, sketch_dir()):
        log("$ " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        log((r.stdout + r.stderr).strip())
        if r.returncode != 0:
            raise RuntimeError(f"arduino-cli failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-400:]}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["ports", "find-cli", "upload"])
    ap.add_argument("port", nargs="?")
    ap.add_argument("fqbn", nargs="?")
    a = ap.parse_args()
    if a.cmd == "ports":
        for p in list_serial_ports():
            print(p.label)
    elif a.cmd == "find-cli":
        print(find_cli() or "not found - download: " + cli_download_url())
    else:
        port = a.port or (likely_arduino_ports() or [PortInfo("", "")])[0].device
        if not port:
            sys.exit("no Arduino found - pass the port")
        cli = find_cli()
        fqbn = a.fqbn or (detect_board(cli, port).get("fqbn") if cli else "") or "arduino:avr:nano"
        upload(port, fqbn)
