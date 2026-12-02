"""Qt helpers for real hardware: wiring diagrams and the Arduino sketch uploader.

* ``WiringDiagram`` draws a wiring spec (boxes with labelled pins, coloured wires) - one spec for the
  stepper bench (Arduino + TMC2208 + AS5600) and one for the robot head (Jetson, Nano 33 IoT IMU,
  TCA9548A + 3 AS5600, 3 TMC2208 over USB-UART). ``WiringDialog`` shows them and saves a PNG.
* ``UploadDialog`` finds arduino-cli (or downloads it after asking), identifies the board and compiles +
  uploads the bench sketch, streaming the output.
"""
from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

import arduino_tools as AT

# ---------------------------------------------------------------------------- wiring specs
# component: (x, y, width, title, subtitle, colour, left pins, right pins)
# wire: (component.pin, component.pin, colour, label)
RED, BLACK, ORANGE, YELLOW, PURPLE, GREY, BLUE, CYAN, GREEN = (
    "#e5484d", "#6e7681", "#ff8a3d", "#f5c518", "#9b6bff", "#9aa3ad", "#3e8cff", "#26c6da", "#3fb950")

WIRING: Dict[str, dict] = {
    "bench": {
        "title": "Stepper bench: Arduino Uno / Nano + TMC2208 + AS5600",
        "size": (1060, 640),
        "parts": {
            "ard": (40, 120, 190, "Arduino Uno / Nano", "USB to the PC", "#0d7c8c",
                    ["USB"], ["D2", "D3", "D4", "D5", "D6", "5V", "GND", "A4 (SDA)", "A5 (SCL)"]),
            "tmc": (430, 40, 190, "TMC2208", "StepStick board", "#7b3fbf",
                    ["STEP", "DIR", "EN", "MS1", "MS2", "VIO", "GND"], ["VM", "GND ", "A1", "A2", "B1", "B2"]),
            "enc": (430, 400, 190, "AS5600", "on the rear shaft", "#1f6feb",
                    ["VCC", "GND", "SDA", "SCL", "DIR"], []),
            "mot": (840, 150, 170, "JK42HS40 stepper", "check coil pairs", "#444c56",
                    ["A+ (black)", "A- (green)", "B+ (red)", "B- (blue)"], []),
            "psu": (840, 40, 170, "12-24 V supply", "+100 µF at VM", "#8b5e00", ["+", "-"], []),
        },
        "wires": [
            ("ard.D2", "tmc.STEP", ORANGE, ""), ("ard.D3", "tmc.DIR", YELLOW, ""), ("ard.D4", "tmc.EN", PURPLE, ""),
            ("ard.D5", "tmc.MS1", GREY, ""), ("ard.D6", "tmc.MS2", GREY, ""), ("ard.5V", "tmc.VIO", RED, ""),
            ("ard.GND", "tmc.GND", BLACK, ""), ("ard.5V", "enc.VCC", RED, ""), ("ard.GND", "enc.GND", BLACK, ""),
            ("ard.A4 (SDA)", "enc.SDA", BLUE, ""), ("ard.A5 (SCL)", "enc.SCL", CYAN, ""),
            ("ard.GND", "enc.DIR", BLACK, ""), ("psu.+", "tmc.VM", RED, ""), ("psu.-", "tmc.GND ", BLACK, ""),
            ("tmc.A1", "mot.A+ (black)", BLACK, ""), ("tmc.A2", "mot.A- (green)", GREEN, ""),
            ("tmc.B1", "mot.B+ (red)", RED, ""), ("tmc.B2", "mot.B- (blue)", BLUE, ""),
        ],
        "notes": [
            "Nano 33 IoT: connect VIO and the AS5600 VCC to 3.3 V instead of 5 V (it is not 5 V tolerant).",
            "All grounds are common: Arduino GND, driver GND and supply minus.",
            "Coil pairs: check with a multimeter (a pair shows ~2 Ω). Swapping one pair only reverses direction.",
            "Never plug / unplug the motor while the supply is on - it destroys the TMC2208.",
            "Set the driver current before the first run: VREF ≈ 1.41 × RMS current with 0.11 Ω sense resistors "
            "(1.0 A RMS → 1.4 V). Start low and check your board's datasheet.",
        ],
    },
    "robot": {
        "title": "Robot head: Jetson Nano + Nano 33 IoT IMU + 3 encoders + 3 TMC2208 (UART mode)",
        "size": (1180, 720),
        "parts": {
            "jet": (40, 200, 220, "Jetson Nano", "40-pin header + USB", "#3b7a1f",
                    [], ["pin 1 (3.3 V)", "pin 2 (5 V)", "pin 3 (SDA)", "pin 5 (SCL)", "pin 6 (GND)",
                         "USB 1", "USB 2", "USB 3"]),
            "imu": (420, 30, 200, "Arduino Nano 33 IoT", "IMU, I²C slave 0x42", "#0d7c8c",
                    ["VIN", "D11 (SDA)", "D13 (SCL)", "GND"], []),
            "mux": (420, 220, 200, "TCA9548A", "I²C mux 0x70", "#1f6feb",
                    ["VIN", "SDA", "SCL", "GND"], ["SD0/SC0", "SD1/SC1", "SD2/SC2"]),
            "e1": (760, 160, 150, "AS5600 #1", "motor 1 (0°)", "#1f6feb", ["SDA/SCL"], []),
            "e2": (760, 250, 150, "AS5600 #2", "motor 2 (120°)", "#1f6feb", ["SDA/SCL"], []),
            "e3": (760, 340, 150, "AS5600 #3", "motor 3 (240°)", "#1f6feb", ["SDA/SCL"], []),
            "u1": (420, 420, 200, "USB-UART #1", "TX via 1 kΩ", "#6e7681", ["USB"], ["TX/RX"]),
            "u2": (420, 500, 200, "USB-UART #2", "TX via 1 kΩ", "#6e7681", ["USB"], ["TX/RX"]),
            "u3": (420, 580, 200, "USB-UART #3", "TX via 1 kΩ", "#6e7681", ["USB"], ["TX/RX"]),
            "t1": (760, 420, 160, "TMC2208 #1", "motor 1", "#7b3fbf", ["PDN_UART"], ["A/B coils"]),
            "t2": (760, 500, 160, "TMC2208 #2", "motor 2", "#7b3fbf", ["PDN_UART"], ["A/B coils"]),
            "t3": (760, 580, 160, "TMC2208 #3", "motor 3", "#7b3fbf", ["PDN_UART"], ["A/B coils"]),
            "m": (990, 470, 150, "3 × JK42HS40", "+ 58 mm omniwheels", "#444c56", ["M1", "M2", "M3"], []),
        },
        "wires": [
            ("jet.pin 2 (5 V)", "imu.VIN", RED, ""), ("jet.pin 3 (SDA)", "imu.D11 (SDA)", BLUE, ""),
            ("jet.pin 5 (SCL)", "imu.D13 (SCL)", CYAN, ""), ("jet.pin 6 (GND)", "imu.GND", BLACK, ""),
            ("jet.pin 1 (3.3 V)", "mux.VIN", RED, ""), ("jet.pin 3 (SDA)", "mux.SDA", BLUE, ""),
            ("jet.pin 5 (SCL)", "mux.SCL", CYAN, ""), ("jet.pin 6 (GND)", "mux.GND", BLACK, ""),
            ("mux.SD0/SC0", "e1.SDA/SCL", BLUE, ""), ("mux.SD1/SC1", "e2.SDA/SCL", BLUE, ""),
            ("mux.SD2/SC2", "e3.SDA/SCL", BLUE, ""),
            ("jet.USB 1", "u1.USB", GREY, ""), ("jet.USB 2", "u2.USB", GREY, ""), ("jet.USB 3", "u3.USB", GREY, ""),
            ("u1.TX/RX", "t1.PDN_UART", ORANGE, ""), ("u2.TX/RX", "t2.PDN_UART", ORANGE, ""),
            ("u3.TX/RX", "t3.PDN_UART", ORANGE, ""),
            ("t1.A/B coils", "m.M1", GREEN, ""), ("t2.A/B coils", "m.M2", GREEN, ""), ("t3.A/B coils", "m.M3", GREEN, ""),
        ],
        "notes": [
            "AS5600: VCC 3.3 V and DIR to GND on every board (not drawn). Each encoder needs its own mux channel "
            "because all AS5600 have address 0x36.",
            "TMC2208: VM to the 12-24 V battery with 100 µF per driver, VIO 3.3 V, EN and MS1/MS2 to GND, "
            "common ground with the Jetson.",
            "PDN_UART: USB-UART RX directly, TX through 1 kΩ (single-wire). Some boards need the PDN/UART "
            "solder bridge closed.",
            "Run the 'Wiring & sign check' step of the bring-up wizard after wiring.",
        ],
    },
}


class WiringDiagram(QtWidgets.QWidget):
    """Draws one WIRING spec; scales to the widget size."""

    def __init__(self, key: str = "bench", parent=None):
        super().__init__(parent)
        self.key = key
        self.setMinimumSize(560, 360)

    def set_key(self, key: str):
        self.key = key
        self.update()

    def pin_pos(self, spec: dict, ref: str) -> Tuple[QPointF, int]:
        comp, pin = ref.split(".", 1)
        x, y, w, _t, _s, _c, left, right = spec["parts"][comp]
        if pin in left:
            return QPointF(x, y + 54 + 22 * left.index(pin)), -1
        return QPointF(x + w, y + 54 + 22 * right.index(pin)), 1

    def render_to(self, p: QtGui.QPainter, w: float, h: float):
        spec = WIRING[self.key]
        sw, sh = spec["size"]
        notes_h = 22 * len(spec["notes"]) + 20
        s = min(w / sw, h / (sh + notes_h))
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(QRectF(0, 0, w, h), QtGui.QColor("#0f1216"))
        p.translate((w - sw * s) / 2, 6)
        p.scale(s, s)
        f = p.font()
        f.setPointSizeF(11)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QtGui.QColor("#e6e9ee"))
        p.drawText(QPointF(10, 18), spec["title"])
        # wires first (under the boxes)
        for a, b, col, _label in spec["wires"]:
            pa, da = self.pin_pos(spec, a)
            pb, db = self.pin_pos(spec, b)
            dx = max(60.0, abs(pb.x() - pa.x()) * 0.45)
            path = QtGui.QPainterPath(pa)
            path.cubicTo(QPointF(pa.x() + da * dx, pa.y()), QPointF(pb.x() + db * dx, pb.y()), pb)
            p.setPen(QtGui.QPen(QtGui.QColor("#000000"), 5.0, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(path)
            p.setPen(QtGui.QPen(QtGui.QColor(col), 3.0, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(path)
        f.setPointSizeF(9)
        for _k, (x, y, bw, title, sub, col, left, right) in spec["parts"].items():
            n = max(len(left), len(right), 1)
            bh = 54 + 22 * (n - 1) + 18
            p.setPen(QtGui.QPen(QtGui.QColor(col).lighter(140), 1.5))
            p.setBrush(QtGui.QColor(col).darker(170))
            p.drawRoundedRect(QRectF(x, y, bw, bh), 8, 8)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QtGui.QColor("#ffffff"))
            p.drawText(QRectF(x, y + 4, bw, 18), Qt.AlignCenter, title)
            f.setBold(False)
            p.setFont(f)
            p.setPen(QtGui.QColor("#c9d1d9"))
            p.drawText(QRectF(x, y + 21, bw, 16), Qt.AlignCenter, sub)
            for side, pins in ((-1, left), (1, right)):
                for i, pin in enumerate(pins):
                    py = y + 54 + 22 * i
                    px = x if side < 0 else x + bw
                    p.setPen(Qt.NoPen)
                    p.setBrush(QtGui.QColor("#ffd27a"))
                    p.drawEllipse(QPointF(px, py), 4, 4)
                    p.setPen(QtGui.QColor("#e6e9ee"))
                    r = QRectF(x + 8, py - 9, bw - 16, 18)
                    p.drawText(r, (Qt.AlignLeft if side < 0 else Qt.AlignRight) | Qt.AlignVCenter, pin.strip())
        p.setPen(QtGui.QColor("#c9d1d9"))
        y0 = sh + 4
        for i, note in enumerate(spec["notes"]):
            p.drawText(QRectF(10, y0 + 22 * i, sw - 20, 20), Qt.AlignLeft | Qt.AlignVCenter, "•  " + note)
        p.restore()

    def paintEvent(self, ev):
        p = QtGui.QPainter(self)
        self.render_to(p, self.width(), self.height())
        p.end()

    def save_png(self, path: str, width: int = 2200):
        spec = WIRING[self.key]
        sw, sh = spec["size"]
        h = int(width * (sh + 22 * len(spec["notes"]) + 30) / sw)
        img = QtGui.QImage(width, h, QtGui.QImage.Format_RGB32)
        p = QtGui.QPainter(img)
        self.render_to(p, width, h)
        p.end()
        img.save(path)
        return path


class WiringDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, key: str = "bench"):
        super().__init__(parent)
        self.setWindowTitle("Wiring diagram")
        self.resize(1180, 820)
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.which = QtWidgets.QComboBox()
        self.which.addItem("Stepper bench (Arduino + one motor)", "bench")
        self.which.addItem("Robot head (Jetson + IMU + 3 motors)", "robot")
        self.which.setCurrentIndex(max(0, self.which.findData(key)))
        row.addWidget(self.which)
        row.addStretch(1)
        save = QtWidgets.QPushButton("Save as PNG…")
        row.addWidget(save)
        v.addLayout(row)
        self.diagram = WiringDiagram(key)
        v.addWidget(self.diagram, 1)
        self.which.currentIndexChanged.connect(lambda i: self.diagram.set_key(self.which.itemData(i)))
        save.clicked.connect(self._save)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _save(self):
        p = QtWidgets.QFileDialog.getSaveFileName(self, "Save wiring diagram", f"wiring_{self.diagram.key}.png",
                                                  "PNG (*.png)")[0]
        if p:
            self.diagram.save_png(p)


# ---------------------------------------------------------------------------- sketch upload
class UploadDialog(QtWidgets.QDialog):
    """Compile + upload arduino_stepper_bench.ino with arduino-cli (downloaded on request)."""
    _download_done = QtCore.Signal(str, str)        # path, error
    _download_progress = QtCore.Signal(int, int)

    def __init__(self, parent=None, port: str = "", on_error=None):
        super().__init__(parent)
        self.on_error = on_error
        self.setWindowTitle("Upload the bench sketch to the Arduino")
        self.resize(720, 520)
        self.cli = AT.find_cli()
        self.proc: Optional[QtCore.QProcess] = None
        self.queue: List[List[str]] = []
        self.success = False
        v = QtWidgets.QVBoxLayout(self)
        info = QtWidgets.QLabel("Uploads <b>arduino_stepper_bench.ino</b> (step pulses + AS5600 reading) to the "
                                "Arduino. Close the Arduino IDE Serial Monitor first. The bench connection in this "
                                "app is closed during the upload.")
        info.setWordWrap(True)
        v.addWidget(info)
        f = QtWidgets.QFormLayout()
        self.port = QtWidgets.QComboBox()
        self.port.setEditable(True)
        for pi in AT.list_serial_ports():
            self.port.addItem(pi.label, pi.device)
        if port:
            i = self.port.findData(port)
            if i >= 0:
                self.port.setCurrentIndex(i)
            else:
                self.port.setEditText(port)
        f.addRow("Port", self.port)
        self.board = QtWidgets.QComboBox()
        self.board.addItem("Detect automatically", "")
        for name, fqbn in AT.BOARDS:
            self.board.addItem(name, fqbn)
        self.board.setToolTip("Clones with a CH340 chip cannot be identified - pick 'Arduino Nano, old bootloader' "
                              "if the upload of 'Arduino Nano' times out.")
        f.addRow("Board", self.board)
        self.cli_lbl = QtWidgets.QLabel()
        self.cli_lbl.setWordWrap(True)
        f.addRow("Arduino tools", self.cli_lbl)
        v.addLayout(f)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setVisible(False)
        v.addWidget(self.progress)
        self.out = QtWidgets.QPlainTextEdit(readOnly=True)
        self.out.setMaximumBlockCount(4000)
        v.addWidget(self.out, 1)
        row = QtWidgets.QHBoxLayout()
        self.btn_download = QtWidgets.QPushButton("Download Arduino tools (~30 MB)")
        self.btn_download.clicked.connect(self.download)
        self.btn_upload = QtWidgets.QPushButton("Upload")
        self.btn_upload.setObjectName("important")
        self.btn_upload.setObjectName("accent")
        self.btn_upload.clicked.connect(self.start_upload)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.reject)
        row.addWidget(self.btn_download)
        row.addStretch(1)
        row.addWidget(self.btn_upload)
        row.addWidget(close)
        v.addLayout(row)
        self._download_done.connect(self._downloaded)
        self._download_progress.connect(lambda d, t: (self.progress.setRange(0, max(t, 1)), self.progress.setValue(d)))
        self._update_cli()

    def _update_cli(self):
        if self.cli:
            self.cli_lbl.setText(f"arduino-cli: {self.cli}")
        else:
            self.cli_lbl.setText("Not found. Download it once (official release from downloads.arduino.cc), or "
                                 "install the Arduino IDE 2.")
        self.btn_download.setVisible(not self.cli)
        self.btn_upload.setEnabled(bool(self.cli))

    def log(self, text: str):
        self.out.appendPlainText(text.rstrip())

    def download(self):
        url = AT.cli_download_url()
        if QtWidgets.QMessageBox.question(self, "Download arduino-cli", f"Download\n{url}\ninto\n"
                                          f"{AT.user_tools_dir()} ?") != QtWidgets.QMessageBox.Yes:
            return
        self.btn_download.setEnabled(False)
        self.progress.setVisible(True)
        self.log(f"Downloading {url} ...")

        def work():
            try:
                path = AT.download_cli(lambda d, t: self._download_progress.emit(d, t))
                self._download_done.emit(path, "")
            except Exception as e:  # reported in the GUI thread
                self._download_done.emit("", f"{type(e).__name__}: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _downloaded(self, path: str, err: str):
        self.progress.setVisible(False)
        self.btn_download.setEnabled(True)
        if err:
            self.log("Download failed: " + err)
            if self.on_error:
                self.on_error(RuntimeError(err), "downloading the Arduino tools")
            return
        self.cli = path
        self.log(f"arduino-cli ready: {path}")
        self._update_cli()

    def selected_port(self) -> str:
        d = self.port.currentData()
        txt = self.port.currentText().strip()
        return d if d and self.port.itemText(self.port.currentIndex()) == txt else txt.split()[0] if txt else ""

    def start_upload(self):
        port = self.selected_port()
        if not port:
            self.log("Choose the Arduino's port first.")
            return
        fqbn = self.board.currentData()
        if not fqbn:
            det = AT.detect_board(self.cli, port)
            fqbn = det.get("fqbn", "")
            if fqbn:
                self.log(f"Detected {det.get('name')} ({fqbn}) on {port}")
            else:
                name, ok = QtWidgets.QInputDialog.getItem(
                    self, "Which board?", "The board on this port could not be identified (typical for clones).\n"
                                          "Which one is it?", [b[0] for b in AT.BOARDS], 1, False)
                if not ok:
                    return
                fqbn = dict(AT.BOARDS)[name]
        self.queue = AT.upload_commands(self.cli, port, fqbn, AT.sketch_dir())
        self.success = False
        self.btn_upload.setEnabled(False)
        self._next()

    def _next(self):
        if not self.queue:
            self.success = True
            self.btn_upload.setEnabled(True)
            self.log("\n✔ Upload finished. Press Connect (or Auto-detect) in the Stepper Bench tab.")
            return
        cmd = self.queue.pop(0)
        self.log("$ " + " ".join(cmd))
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.log(bytes(self.proc.readAllStandardOutput()).decode(errors="replace")))
        self.proc.finished.connect(self._finished)
        self.proc.errorOccurred.connect(lambda e: self._finished(-1, None) if e == QtCore.QProcess.FailedToStart
                                        else None)
        self.proc.start(cmd[0], cmd[1:])

    def _finished(self, code, _status):
        if code != 0:
            self.queue = []
            self.btn_upload.setEnabled(True)
            text = self.out.toPlainText()[-1500:]
            self.log(f"\n✘ arduino-cli stopped with exit code {code}.")
            hint = ""
            low = text.lower()
            if "not in sync" in low or "timeout" in low:
                hint = "If this is a Nano clone, choose 'Arduino Nano, old bootloader' and upload again."
            elif "permission denied" in low or "access is denied" in low or "busy" in low:
                hint = "The port is busy - close the Serial Monitor / disconnect the bench in the app."
            elif "no such file" in low or "not found" in low:
                hint = "Check the port (unplug / replug the Arduino and refresh)."
            if hint:
                self.log("Hint: " + hint)
            return
        self._next()
