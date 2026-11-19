"""Compile the Arduino stepper-bench sketch on the host (mock Arduino API in tests/arduino_mock) and check that
it produces exactly the same command profiles as stepper_bench.profile_value(), that the step rates match the
microstep setting, and that a 'move' turns the (mock) shaft by the requested number of revolutions.

Run:  python tests/test_arduino_sketch.py      (skipped when g++ is not installed)
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from config_and_distributions import default_config  # noqa: E402
from stepper_bench import analyze, profile_value, trace_from_samples  # noqa: E402


def _build():
    gxx = shutil.which("g++")
    if not gxx:
        return None
    exe = os.path.join(tempfile.mkdtemp(), "sketch_host")
    subprocess.check_call([gxx, "-std=c++14", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                           "-I", os.path.join(HERE, "arduino_mock"), "-o", exe,
                           os.path.join(HERE, "arduino_mock", "harness.cpp")])
    return exe


def _run(exe, command, seconds):
    out = subprocess.run([exe, command, str(seconds)], capture_output=True, text=True, check=True).stdout
    samples = []
    for line in out.splitlines():
        p = line.split()
        if p and p[0] == "D":
            samples.append({"t_s": int(p[1]) / 1000.0, "cmd_rads": int(p[2]) / 1000.0, "step_hz": float(p[3]),
                            "enc_raw": float(p[4]), "magnet": int(p[5])})
    return samples, out


def test_sketch_matches_python_profiles():
    exe = _build()
    if exe is None:
        print("g++ not found - skipped")
        return
    cfg = default_config()
    spr = 200 * 16 / (2 * math.pi)
    for name, amp, dur, freq, revs in (("step", 10.0, 4.0, 1.0, 5.0), ("staircase", 20.0, 6.0, 1.0, 5.0),
                                       ("ramp", 30.0, 4.0, 1.0, 5.0), ("sine", 15.0, 3.0, 1.5, 5.0),
                                       ("move", 12.0, 0.0, 1.0, 3.0)):
        total = (revs * 2 * math.pi / amp + 1.0) if name == "move" else dur
        samples, out = _run(exe, f"RUN {name} {amp} {dur} {freq} {revs}", total + 0.5)
        assert "END" in out, name
        assert abs(len(samples) - round(total * 100)) <= 1, (name, len(samples))
        for s in samples:
            ref = profile_value(name, s["t_s"], amp, dur, freq, revs)
            assert abs(s["cmd_rads"] - ref) < 2e-3, (name, s["t_s"], s["cmd_rads"], ref)
            assert abs(s["step_hz"] - round(s["cmd_rads"] * spr)) <= 1, (name, s)
        if name == "move":
            a = analyze(trace_from_samples(samples, cfg), cfg)
            assert abs(a["turns_measured"] - revs) < 0.02, a["turns_measured"]


def test_sketch_protocol_misc():
    exe = _build()
    if exe is None:
        return
    _, out = _run(exe, "PING", 0.1)
    assert "PONG bb8-bench 1 16" in out
    _, out = _run(exe, "MS 8", 0.1)
    assert "microsteps 8" in out
    samples, out = _run(exe, "V 5.0", 0.5)
    assert samples and all(abs(s["cmd_rads"] - 5.0) < 1e-3 for s in samples)
    assert all(s["step_hz"] == round(5.0 * 200 * 16 / (2 * math.pi)) for s in samples)


if __name__ == "__main__":
    test_sketch_matches_python_profiles()
    test_sketch_protocol_misc()
    print("arduino sketch tests OK")
