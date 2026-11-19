#!/usr/bin/env python3
"""
jetson_agent.py - lets the BB-8 desktop app control this robot over the network
===============================================================================

Run on the Jetson, inside the unpacked package folder:

    python3 jetson_agent.py                 # listens on port 8765, prints the access key

The desktop app (tab "Robot (Jetson)") connects with the robot's IP address and the access key, then can:

* upload a trained policy / update the geometry in robot_hw_config.json,
* start and stop jetson_control_loop.py (balance with the RL policy or the classical controller, or one of
  the bring-up tests), answer its prompts ("tilt the head ... then press Enter"),
* receive live telemetry and the test results (verification_results/*.json, bench logs),
* EMERGENCY STOP: stops the runner and commands zero speed on every TMC2208.

Safety: if the app disconnects while the robot runs, the run is stopped after 2 s (unless it was started with
"keep running when the PC disconnects"). Only one app can be connected at a time.

Security: only the fixed commands below exist - there is no remote shell. Every connection must present the
access key from agent_token.txt (created on first start). Uploads are limited to this folder.

Protocol (TCP, one JSON object per line):  -> {"cmd": "...", "id": n, ...}   <- {"type": "...", "id": n, ...}
Only the Python standard library is used (works with the Python 3.6 of JetPack 4).
"""
import argparse
import base64
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

AGENT_VERSION = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = ("signs", "imu-noise", "encoder-turns", "motor-step", "ratio", "spin", "straight", "fall-time", "bench")
UPLOAD_EXT = (".onnx", ".json", ".so", ".csv", ".txt", ".h", ".cpp")
GEOMETRY_KEYS = ("control_hz", "ball_radius_m", "wheel_radius_m", "zenith_angle_deg", "wheel_azimuths_deg",
                 "max_wheel_speed_rads", "full_steps_per_rev", "microsteps", "tilt_cutoff_deg", "deadband_rads",
                 "encoder_velocity_lpf_alpha", "hold_start_position", "target_enabled", "target_x_m", "target_y_m",
                 "policy_onnx", "imu_height_m", "head_cog_height_m")
MAX_LINE = 64 * 1024 * 1024


def safe_path(root, rel):
    """Path inside ``root`` or ValueError (no absolute paths, no '..')."""
    rel = str(rel).replace("\\", "/")
    if rel.startswith("/") or (len(rel) > 1 and rel[1] == ":"):
        raise ValueError("absolute paths are not allowed: %r" % rel)
    rel = rel.strip("/")
    full = os.path.normpath(os.path.join(root, rel))
    if not rel or not (full + os.sep).startswith(os.path.normpath(root) + os.sep):
        raise ValueError("path outside the package folder: %r" % rel)
    return full


def cpu_temp_c():
    best = None
    base = "/sys/devices/virtual/thermal"
    try:
        for z in os.listdir(base):
            p = os.path.join(base, z, "temp")
            if os.path.isfile(p):
                v = int(open(p).read().strip()) / 1000.0
                best = v if best is None else max(best, v)
    except Exception:
        pass
    return best


class Run:
    """One jetson_control_loop.py process."""

    def __init__(self, agent, argv, desc, keep_running):
        self.agent = agent
        self.desc = desc
        self.keep_running = keep_running
        self.started = time.time()
        self.results_before = set(agent.result_files())
        self.proc = subprocess.Popen(argv, cwd=agent.dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
        self.code = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("TEL "):
                try:
                    msg = json.loads(line[4:])
                    msg["type"] = "tel"
                    self.agent.send(msg)
                except ValueError:
                    pass
            elif line.startswith("PROMPT "):
                self.agent.send({"type": "prompt", "text": line[7:]})
            else:
                self.agent.send({"type": "log", "line": line})
        self.code = self.proc.wait()
        self.agent.run_finished(self)

    def input(self, text):
        try:
            self.proc.stdin.write(text.rstrip("\n") + "\n")
            self.proc.stdin.flush()
        except Exception:
            pass

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)        # runner stops the motors in its finally block

    def alive(self):
        return self.proc.poll() is None


class Agent:
    def __init__(self, directory, port, bind, token, python, sim_only=False, repo=None):
        self.sim_only, self.repo = sim_only, repo
        self.dir = os.path.abspath(directory)
        self.port, self.bind, self.token, self.python = port, bind, token, python
        self.runner = os.path.join(self.dir, "jetson_control_loop.py")
        self.conn = None
        self.conn_lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.run = None
        self.last_disconnect = None

    # ------------------------------------------------------------------ helpers
    def send(self, msg):
        data = (json.dumps(msg) + "\n").encode()
        with self.send_lock:
            c = self.conn
            if c is None:
                return
            try:
                c.sendall(data)
            except OSError:
                pass

    def result_files(self):
        d = os.path.join(self.dir, "verification_results")
        if not os.path.isdir(d):
            return []
        return [os.path.join("verification_results", f) for f in sorted(os.listdir(d))]

    def list_files(self):
        out = []
        for root, dirs, files in os.walk(self.dir):
            dirs[:] = [d for d in dirs if d not in ("build", "__pycache__", ".git")]
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), self.dir).replace("\\", "/")
                out.append({"name": rel, "size": os.path.getsize(os.path.join(root, f)),
                            "mtime": os.path.getmtime(os.path.join(root, f))})
        return out

    def status(self):
        st = {"type": "status", "agent": AGENT_VERSION, "host": socket.gethostname(), "dir": self.dir,
              "cpu_temp_c": cpu_temp_c(), "running": bool(self.run and self.run.alive()),
              "run": self.run.desc if self.run and self.run.alive() else None,
              "python": sys.version.split()[0], "sim_only": self.sim_only}
        try:
            st["load"] = os.getloadavg()[0]
        except (OSError, AttributeError):
            st["load"] = None
        try:
            st["disk_free_mb"] = int(shutil.disk_usage(self.dir).free / 1e6)
        except OSError:
            st["disk_free_mb"] = None
        cfg = os.path.join(self.dir, "robot_hw_config.json")
        try:
            hw = json.load(open(cfg))
            st["config"] = {k: hw.get(k) for k in ("ball_radius_m", "wheel_radius_m", "zenith_angle_deg",
                                                    "policy_onnx", "motor_driver_mode")}
        except Exception:
            st["config"] = None
        st["policies"] = [f["name"] for f in self.list_files() if f["name"].endswith(".onnx")]
        return st

    # ------------------------------------------------------------------ runs
    def build_argv(self, m):
        a = [self.python, "-u", self.runner, "--stream"]
        test = m.get("test") or ""
        if test:
            if test not in TESTS:
                raise ValueError("unknown test %r" % test)
            a += ["--test", test]
        else:
            ctrl = m.get("controller", "policy")
            if ctrl == "classical":
                a += ["--controller", "classical"]
            elif ctrl == "policy":
                if m.get("policy"):
                    a += ["--policy", safe_path(self.dir, m["policy"])]
            else:
                raise ValueError("unknown controller %r" % ctrl)
            if m.get("target"):
                a += ["--target", str(float(m["target"][0])), str(float(m["target"][1]))]
        for key, flag, typ in (("seconds", "--seconds", float), ("test_speed", "--test-speed", float),
                               ("test_speed_ms", "--test-speed-ms", float), ("revs", "--revs", int),
                               ("freq", "--freq", float), ("motor", "--motor", int),
                               ("stream_hz", "--stream-hz", float)):
            if m.get(key) is not None:
                a += [flag, str(typ(m[key]))]
        if m.get("profile"):
            if m["profile"] not in ("step", "staircase", "ramp", "sine", "move"):
                raise ValueError("unknown profile")
            a += ["--profile", m["profile"]]
        if m.get("dry_run"):
            a.append("--dry-run")
        if m.get("sil") or self.sim_only:
            a += ["--sil", "--realtime"]
            if self.repo:
                a += ["--repo", self.repo]
        return a

    def start_run(self, m):
        if self.run and self.run.alive():
            raise RuntimeError("a run is already active - stop it first")
        argv = self.build_argv(m)
        desc = {"test": m.get("test") or None, "controller": m.get("controller", "policy"),
                "sil": bool(m.get("sil") or self.sim_only), "dry_run": bool(m.get("dry_run")), "started": time.time()}
        self.run = Run(self, argv, desc, bool(m.get("keep_running")))
        self.send({"type": "started", "run": desc, "argv": argv[2:]})

    def run_finished(self, run):
        new = [f for f in self.result_files() if f not in run.results_before]
        results = []
        for rel in new:
            p = os.path.join(self.dir, rel)
            try:
                if os.path.getsize(p) > 8 * 1024 * 1024:
                    continue
                with open(p, "rb") as f:
                    results.append({"name": rel, "data": base64.b64encode(f.read()).decode()})
            except OSError:
                pass
        self.send({"type": "exit", "code": run.code, "run": run.desc, "results": results})

    def emergency_stop(self):
        r = self.run
        if r is not None and r.alive():
            r.stop()
            t0 = time.time()
            while r.alive() and time.time() - t0 < 0.5:
                time.sleep(0.02)
            if r.alive():
                r.proc.kill()
        if not self.sim_only and not (r and (r.desc.get("sil") or r.desc.get("dry_run"))):
            out = subprocess.run([self.python, self.runner, "--stop-motors"], cwd=self.dir, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, universal_newlines=True, timeout=10).stdout
            self.send({"type": "log", "line": "E-STOP: " + out.strip().replace("\n", " | ")})
        self.send({"type": "estopped"})

    # ------------------------------------------------------------------ commands
    def handle(self, m):
        cmd = m.get("cmd")
        if cmd == "ping":
            return {"type": "pong", "running": bool(self.run and self.run.alive())}
        if cmd == "status":
            return self.status()
        if cmd == "files":
            return {"type": "files", "files": self.list_files()}
        if cmd == "upload":
            path = safe_path(self.dir, m["name"])
            if not path.endswith(UPLOAD_EXT):
                raise ValueError("file type not allowed: %s" % os.path.basename(path))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(base64.b64decode(m["data"]))
            os.replace(tmp, path)
            return {"type": "uploaded", "name": m["name"], "size": os.path.getsize(path)}
        if cmd == "get_file":
            path = safe_path(self.dir, m["name"])
            if os.path.getsize(path) > 32 * 1024 * 1024:
                raise ValueError("file too large")
            with open(path, "rb") as f:
                return {"type": "file", "name": m["name"], "data": base64.b64encode(f.read()).decode()}
        if cmd == "update_config":
            path = os.path.join(self.dir, "robot_hw_config.json")
            hw = json.load(open(path))
            changed = {}
            for k, v in (m.get("values") or {}).items():
                if k in GEOMETRY_KEYS and hw.get(k) != v:
                    changed[k] = [hw.get(k), v]
                    hw[k] = v
            if changed:
                shutil.copy2(path, path + ".bak")
                with open(path, "w") as f:
                    json.dump(hw, f, indent=2)
            return {"type": "config_updated", "changed": changed}
        if cmd == "start":
            self.start_run(m)
            return {"type": "ok"}
        if cmd == "input":
            if self.run and self.run.alive():
                self.run.input(m.get("text", ""))
            return {"type": "ok"}
        if cmd == "stop":
            if self.run:
                self.run.stop()
            return {"type": "ok"}
        if cmd == "estop":
            self.emergency_stop()
            return {"type": "ok"}
        raise ValueError("unknown command %r" % cmd)

    def serve_client(self, conn, addr):
        f = conn.makefile("rb")
        try:
            first = json.loads(f.readline(MAX_LINE).decode() or "{}")
            if first.get("cmd") != "hello" or not secrets.compare_digest(str(first.get("token", "")), self.token):
                conn.sendall(b'{"type": "error", "error": "bad token"}\n')
                return
            with self.conn_lock:
                if self.conn is not None:
                    conn.sendall(b'{"type": "error", "error": "busy: another app is connected"}\n')
                    return
                self.conn = conn
            self.last_disconnect = None
            hello = self.status()
            hello.update(type="hello", id=first.get("id"))
            self.send(hello)
            print("app connected from %s:%d" % addr, flush=True)
            while True:
                line = f.readline(MAX_LINE)
                if not line:
                    break
                m = None
                try:
                    m = json.loads(line.decode())
                    reply = self.handle(m)
                    if reply is not None:
                        reply["id"] = m.get("id")
                        self.send(reply)
                except Exception as e:  # report to the app, keep serving
                    self.send({"type": "error", "id": (m.get("id") if isinstance(m, dict) else None),
                               "error": "%s: %s" % (type(e).__name__, e)})
        except (OSError, ValueError):
            pass
        finally:
            with self.conn_lock:
                if self.conn is conn:
                    self.conn = None
                    self.last_disconnect = time.time()
                    print("app disconnected", flush=True)
            try:
                conn.close()
            except OSError:
                pass

    def watchdog(self):
        while True:
            time.sleep(0.2)
            r, t = self.run, self.last_disconnect
            if r and r.alive() and not r.keep_running and self.conn is None and t and time.time() - t > 2.0:
                print("app disconnected during a run -> stopping the run", flush=True)
                r.stop()
                self.last_disconnect = None

    def serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.bind, self.port))
        srv.listen(2)
        threading.Thread(target=self.watchdog, daemon=True).start()
        print("BB-8 agent %s listening on %s:%d (folder %s)" % (AGENT_VERSION, self.bind, self.port, self.dir),
              flush=True)
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.serve_client, args=(conn, addr), daemon=True).start()


def load_token(directory, given=None):
    if given:
        return given
    p = os.path.join(directory, "agent_token.txt")
    if os.path.isfile(p):
        t = open(p).read().strip()
        if t:
            return t
    t = secrets.token_urlsafe(9)
    with open(p, "w") as f:
        f.write(t + "\n")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return t


def main():
    ap = argparse.ArgumentParser(description="BB-8 robot agent for the desktop app")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="0.0.0.0", help="address to listen on (127.0.0.1 = this machine only)")
    ap.add_argument("--dir", default=HERE, help="package folder (robot_hw_config.json, jetson_control_loop.py)")
    ap.add_argument("--token", help="access key (default: agent_token.txt, created on first start)")
    ap.add_argument("--python", default=sys.executable, help="Python used to start jetson_control_loop.py")
    ap.add_argument("--sim-only", action="store_true",
                    help="simulated robot for rehearsals on a PC: every run uses --sil, motors are never touched")
    ap.add_argument("--repo", help="BB-8 RL Suite folder (needed by --sim-only / SIL runs)")
    a = ap.parse_args()
    token = load_token(a.dir, a.token)
    print("Access key: %s   (enter it in the desktop app, tab 'Robot (Jetson)')" % token, flush=True)
    try:
        ips = sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
        print("This robot's address(es): %s" % ", ".join(ips), flush=True)
    except OSError:
        pass
    Agent(a.dir, a.port, a.bind, token, a.python, a.sim_only, a.repo).serve()


if __name__ == "__main__":
    main()
