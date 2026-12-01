"""Client for deployment_jetson/jetson_agent.py (no Qt, so it is testable and scriptable).

    link = RobotLink.connect("192.168.1.50", 8765, "access-key")
    print(link.status())
    link.upload_file("policy/best_policy.onnx", "workspace/best_policy.onnx")
    link.start(controller="classical", seconds=10)
    for ev in link.drain(): ...           # {"type": "tel"|"log"|"prompt"|"exit"|"estopped"|...}
    link.estop()

``start_simulated_robot`` runs the agent on this PC in --sim-only mode (every run is software-in-the-loop with
the MuJoCo model) so the whole robot workflow can be rehearsed without hardware.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORT = 8765


class AgentError(RuntimeError):
    pass


class RobotLink:
    def __init__(self, sock: socket.socket, hello: dict, rfile=None):
        self.sock = sock
        self.hello = hello
        self.events: "queue.Queue[dict]" = queue.Queue()
        self._replies: Dict[int, dict] = {}
        self._cv = threading.Condition()
        self._id = 0
        self._send_lock = threading.Lock()
        self.closed = False
        self.close_reason = ""
        self._rfile = rfile or sock.makefile("rb")
        threading.Thread(target=self._reader, daemon=True).start()

    # ------------------------------------------------------------------ connect
    @classmethod
    def connect(cls, host: str, port: int = DEFAULT_PORT, token: str = "", timeout: float = 5.0) -> "RobotLink":
        sock = socket.create_connection((host, int(port)), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall((json.dumps({"cmd": "hello", "token": token, "id": 0, "client": "bb8-studio"}) + "\n").encode())
        f = sock.makefile("rb")
        line = f.readline()
        if not line:
            sock.close()
            raise ConnectionResetError("the robot agent closed the connection")
        hello = json.loads(line.decode())
        if hello.get("type") == "error":
            sock.close()
            raise AgentError(hello.get("error", "refused"))
        sock.settimeout(None)
        return cls(sock, hello, f)

    # ------------------------------------------------------------------ transport
    def _reader(self):
        try:
            for line in self._rfile:
                try:
                    m = json.loads(line.decode())
                except ValueError:
                    continue
                mid = m.get("id")
                if mid is not None and m.get("type") not in ("tel", "log", "prompt"):
                    with self._cv:
                        self._replies[mid] = m
                        self._cv.notify_all()
                    if m.get("type") in ("error", "status"):
                        self.events.put(m)
                else:
                    self.events.put(m)
        except (OSError, ValueError):
            pass
        self.closed = True
        self.close_reason = self.close_reason or "connection closed"
        self.events.put({"type": "disconnected"})
        with self._cv:
            self._cv.notify_all()

    def send(self, cmd: str, **kw) -> int:
        if self.closed:
            raise ConnectionResetError("not connected to the robot")
        with self._send_lock:
            self._id += 1
            mid = self._id
            self.sock.sendall((json.dumps(dict(kw, cmd=cmd, id=mid)) + "\n").encode())
        return mid

    def request(self, cmd: str, timeout: float = 10.0, **kw) -> dict:
        mid = self.send(cmd, **kw)
        t_end = time.time() + timeout
        with self._cv:
            while mid not in self._replies:
                left = t_end - time.time()
                if left <= 0 or self.closed:
                    raise TimeoutError(f"the robot did not answer '{cmd}' (timed out)") if not self.closed \
                        else ConnectionResetError("connection closed")
                self._cv.wait(left)
            r = self._replies.pop(mid)
        if r.get("type") == "error":
            raise AgentError(r.get("error", "error"))
        return r

    def drain(self, max_items: int = 100000) -> List[dict]:
        out = []
        while len(out) < max_items:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                break
        return out

    def close(self):
        self.close_reason = "closed by the app"
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.closed = True

    # ------------------------------------------------------------------ commands
    def status(self) -> dict:
        return self.request("status")

    def files(self) -> List[dict]:
        return self.request("files")["files"]

    def upload_bytes(self, name: str, data: bytes) -> dict:
        return self.request("upload", timeout=60, name=name, data=base64.b64encode(data).decode())

    def upload_file(self, name: str, path: str) -> dict:
        with open(path, "rb") as f:
            return self.upload_bytes(name, f.read())

    def get_file(self, name: str) -> bytes:
        return base64.b64decode(self.request("get_file", timeout=60, name=name)["data"])

    def update_config(self, values: dict) -> dict:
        return self.request("update_config", values=values)

    def start(self, **run) -> dict:
        return self.request("start", **run)

    def answer(self, text: str = "") -> None:
        self.request("input", text=text)

    def stop(self) -> None:
        self.request("stop")

    def estop(self) -> None:
        self.request("estop", timeout=15)


# ---------------------------------------------------------------------------- simulated robot on this PC
def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_simulated_robot(cfg, policy_onnx: Optional[str] = None, python: Optional[str] = None) -> dict:
    """Build a Jetson package for ``cfg``, unpack it to a temp folder and run its agent in --sim-only mode on
    127.0.0.1. Returns {"proc", "host", "port", "token", "dir"}; stop with ``stop_simulated_robot``."""
    if getattr(sys, "frozen", False):
        raise RuntimeError("the simulated robot needs the Python sources (run main_gui.py instead of the .exe)")
    from deployment_package import build_jetson_package
    work = tempfile.mkdtemp(prefix="bb8_simrobot_")
    z = build_jetson_package(cfg, work, policy_onnx, os.path.splitext(policy_onnx)[0] + ".json" if policy_onnx else None)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(work)
    pkg = os.path.join(work, "bb8_jetson")
    token = secrets.token_urlsafe(9)
    py = python or sys.executable
    log_path = os.path.join(work, "agent.log")
    for attempt in range(3):              # a "free" port can be taken by someone else before the agent binds it
        port = free_port()
        with open(log_path, "w") as log:
            proc = subprocess.Popen([py, "-u", os.path.join(pkg, "jetson_agent.py"), "--sim-only", "--repo", HERE,
                                     "--bind", "127.0.0.1", "--port", str(port), "--token", token, "--dir", pkg],
                                    stdout=log, stderr=subprocess.STDOUT)
        t0, up = time.time(), False
        while time.time() - t0 < 15 and proc.poll() is None:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
                up = True
                break
            except OSError:
                time.sleep(0.1)
        if up:
            break
        if proc.poll() is None:
            proc.kill()
        if attempt == 2:
            try:
                tail = open(log_path).read().strip().splitlines()[-3:]
            except OSError:
                tail = []
            raise RuntimeError("the simulated robot agent did not start" + (": " + " | ".join(tail) if tail else ""))
    return {"proc": proc, "host": "127.0.0.1", "port": port, "token": token, "dir": pkg, "work": work}


def stop_simulated_robot(sim: Optional[dict]) -> None:
    if not sim:
        return
    p = sim.get("proc")
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(3)
        except subprocess.TimeoutExpired:
            p.kill()
    shutil.rmtree(sim.get("work", ""), ignore_errors=True)


def hw_geometry_values(cfg) -> dict:
    """Geometry/timing fields of robot_hw_config.json generated from the simulator config."""
    from deployment_package import hw_config_from_app
    hw = hw_config_from_app(cfg, {})
    keys = ("control_hz", "ball_radius_m", "wheel_radius_m", "zenith_angle_deg", "wheel_azimuths_deg",
            "max_wheel_speed_rads", "full_steps_per_rev", "microsteps", "tilt_cutoff_deg", "deadband_rads",
            "encoder_velocity_lpf_alpha", "hold_start_position", "imu_height_m", "head_cog_height_m")
    return {k: hw[k] for k in keys if k in hw}
