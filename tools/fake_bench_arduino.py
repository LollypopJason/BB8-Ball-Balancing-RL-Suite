#!/usr/bin/env python3
"""Fake stepper-bench Arduino on a virtual serial port (Linux / macOS pty).

Speaks the exact protocol of deployment_jetson/arduino_stepper_bench/arduino_stepper_bench.ino and answers with
the simulated stepper (stepper_bench.StepperModel), so the desktop app's live bench mode can be tried and tested
without hardware. Inject imperfections to see how the comparison reacts:

    python tools/fake_bench_arduino.py --latency 0.03 --real-microsteps 8
    -> prints e.g. "/dev/pts/7"; enter that port in the app (Stepper Bench -> Hardware) and press Connect.
"""
import argparse
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_and_distributions import default_config  # noqa: E402
from stepper_bench import StepperModel, profile_value  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latency", type=float, default=0.0, help="extra command latency of the 'real' motor [s]")
    ap.add_argument("--real-microsteps", type=int, default=0, help="microsteps the 'driver' really uses (mismatch test)")
    ap.add_argument("--load", choices=["none", "omniwheel", "disc"], default="omniwheel")
    ap.add_argument("--fast", action="store_true", help="do not pace samples in real time")
    ap.add_argument("--port-file", help="write the virtual port name into this file")
    a = ap.parse_args(argv)

    master, slave = os.openpty()
    name = os.ttyname(slave)
    print(name, flush=True)
    if a.port_file:
        with open(a.port_file, "w") as f:
            f.write(name)
    cfg = default_config()
    cfg.bench.load = a.load
    microsteps = 16
    model = None
    state = {"mode": None, "k": 0, "args": None, "v": 0.0}

    def new_model():
        c = cfg.copy()
        c.bench.latency_s = a.latency
        c.bench.microsteps = a.real_microsteps or microsteps
        return StepperModel(c), (a.real_microsteps or microsteps) / microsteps

    def out(line):
        os.write(master, (line + "\n").encode())

    out("MSG bb8-bench ready (simulated)")
    buf = b""
    t_next = time.time()
    while True:
        r, _, _ = select.select([master], [], [], 0.002)
        if r:
            try:
                buf += os.read(master, 1024)
            except OSError:
                return 0
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                p = line.decode(errors="replace").split()
                if not p:
                    continue
                if p[0] == "PING":
                    out(f"PONG bb8-bench 1 {microsteps}")
                elif p[0] == "MS" and len(p) > 1:
                    microsteps = int(p[1])
                    out(f"MSG microsteps {microsteps}")
                elif p[0] == "RUN":
                    vals = [float(x) for x in p[2:6]]
                    state.update(mode="run", k=0, args=(p[1], *vals))
                    model, scale = new_model()
                    state["scale"] = scale
                    t_next = time.time()
                elif p[0] == "V":
                    if state["mode"] != "manual":
                        model, scale = new_model()
                        state.update(k=0, scale=scale)
                    state.update(mode="manual", v=float(p[1]))
                    t_next = time.time()
                elif p[0] == "STOP":
                    state["mode"] = None
                    out("END")
        if state["mode"] and (a.fast or time.time() >= t_next):
            t_next += 0.01
            t = state["k"] * 0.01
            if state["mode"] == "run":
                name_, amp, dur, freq, revs = state["args"]
                total = revs * 2 * 3.14159265358979 / max(abs(amp), 1e-3) + 1.0 if name_ == "move" else dur
                if t >= total:
                    state["mode"] = None
                    out("END")
                    continue
                cmd = profile_value(name_, t, amp, dur, freq, revs)
            else:
                cmd = state["v"]
            # the 'driver' may use a different microstep setting than the sketch assumes -> speed scales
            s = model.step(cmd / state["scale"])
            hz = int(s["step_hz"])     # step rate actually emitted (after the injected latency), like the sketch
            out(f"D {int(round(t * 1000))} {int(round(cmd * 1000))} {hz} {int(s['enc_raw'])} 1")
            state["k"] += 1


if __name__ == "__main__":
    sys.exit(main())
