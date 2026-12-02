"""
cpp_guide.py
============

Implementation guide for an exported C++ policy: how to call it from *your own* code, exactly which inputs it
needs (unit, frame, sign, where the value comes from) and what its outputs mean.

``write_cpp_guide(snap, out_dir, cfg)`` writes, next to ``bb8_policy_inference.h/.cpp``:

* ``IMPLEMENTATION_GUIDE.md``  the explanation (generated for *this* policy: active inputs, scales, rate)
* ``example_main.cpp``         a complete control loop with four hardware stubs to replace; it compiles as is
* ``io_diagram.svg``           block diagram sensors -> inputs -> policy -> outputs -> drivers

The same content is shown in the app (``CppGuideDialog`` in gui_addons) without exporting anything.
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import Dict, List, Optional, Sequence, Tuple

from config_and_distributions import ALL_OBS_CHANNELS, ALL_OBS_SCALES, OBS_GROUPS, AppConfig

GUIDE_FILE = "IMPLEMENTATION_GUIDE.md"
EXAMPLE_FILE = "example_main.cpp"
DIAGRAM_FILE = "io_diagram.svg"

# name -> (short meaning, how to get it on the robot)
CHANNEL_INFO: Dict[str, Tuple[str, str]] = {
    "imu_roll_rad": ("Roll of the head", "IMU orientation, ZYX Euler angle about head x (forward). "
                     "Positive = right side down."),
    "imu_pitch_rad": ("Pitch of the head", "IMU orientation, ZYX Euler angle about head y (left). "
                      "Positive = front (eye side) down."),
    "imu_yaw_rad": ("Heading", "IMU orientation about the vertical, wrapped to [-pi, pi]. Gyro-integrated is fine "
                    "(no magnetometer needed): 0 = heading at start-up."),
    "imu_gx_rads": ("Angular rate about head x", "Gyro, head frame. deg/s x pi/180."),
    "imu_gy_rads": ("Angular rate about head y", "Gyro, head frame. deg/s x pi/180."),
    "imu_gz_rads": ("Angular rate about head z", "Gyro, head frame. deg/s x pi/180."),
    "imu_ax_ms2": ("Specific force along head x", "Accelerometer, head frame, in m/s^2 (g x 9.81). "
                   "Level and still: (0, 0, +9.81)."),
    "imu_ay_ms2": ("Specific force along head y", "Accelerometer, head frame, m/s^2."),
    "imu_az_ms2": ("Specific force along head z", "Accelerometer, head frame, m/s^2 (+9.81 when level)."),
    "target_dx_m": ("Target error, forward", "Target minus odometry position, rotated into the heading frame "
                    "(yaw), length clipped to 2 m. No waypoint: target = start point (holds position)."),
    "target_dy_m": ("Target error, left", "Same as target_dx_m, the left (y) component."),
}
for _i in (1, 2, 3):
    CHANNEL_INFO[f"enc{_i}_vel_rads"] = (
        f"Wheel {_i} speed", f"Magnetic encoder of motor {_i}: unwrapped angle difference / dt, low-pass filtered. "
        f"Positive = the direction motor {_i} turns for a positive command.")
    CHANNEL_INFO[f"enc{_i}_pos_rad"] = (f"Wheel {_i} angle", f"Absolute encoder angle of motor {_i}, wrapped to "
                                        "[-pi, pi].")
    CHANNEL_INFO[f"prev_motor{_i}_cmd"] = (
        f"Last command to motor {_i}", f"The normalised output of the previous call (out.norm[{_i - 1}]); "
        "0 on the first call.")

GROUP_OF = {c: g for g in OBS_GROUPS for c in g.channels}
SCALE_OF = dict(zip(ALL_OBS_CHANNELS, ALL_OBS_SCALES))
SOURCE_OF_GROUP = {"imu_rpy": "IMU", "imu_gyro": "IMU", "imu_accel": "IMU", "enc_vel": "Encoders",
                   "enc_pos": "Encoders", "target_err": "Odometry", "prev_cmd": "Previous output"}


def _frame(snap) -> list:
    """Channels of one reading (a policy with memory also gets the older readings: name@t-1, ...)."""
    return [n for n in snap.obs_names if "@t-" not in n]


def _history(snap) -> int:
    return max(1, int((snap.meta or {}).get("obs_history", 1) or 1))


def _is_robot_policy(snap) -> bool:
    return all(n in SCALE_OF for n in _frame(snap))


def _geometry(cfg: Optional[AppConfig]) -> dict:
    if cfg is None:
        return {}
    rc = cfg.robot
    return {"azimuths": list(rc.wheel_azimuths_deg), "zenith": rc.zenith_angle_deg, "ball_r": rc.ball_radius_m,
            "wheel_r": rc.wheel_radius_m, "microsteps": getattr(rc, "microsteps", None),
            "tilt_cutoff": min(cfg.episode.fall_tilt_deg + 5.0, 45.0), "fall_tilt": cfg.episode.fall_tilt_deg}


def io_rows(snap) -> List[dict]:
    """One row per input channel of the C++ entry points (all 20; ``used`` = read by this policy)."""
    rows = []
    for i, c in enumerate(ALL_OBS_CHANNELS):
        g = GROUP_OF[c]
        meaning, how = CHANNEL_INFO.get(c, (c, ""))
        sat = snap.obs_clip / SCALE_OF[c] if SCALE_OF[c] else float("inf")
        rows.append({"index": i, "name": c, "unit": g.units, "used": c in _frame(snap), "meaning": meaning,
                     "how": how, "source": SOURCE_OF_GROUP.get(g.key, ""), "saturates": sat})
    return rows


def output_rows(snap) -> List[dict]:
    torque = snap.action_mode == "torque"
    rows = []
    for j, a in enumerate(("motor1", "motor2", "motor3")):
        used = a in snap.action_names
        if torque:
            rows.append({"name": a, "used": used, "field": f"out.torque_nm[{j}]",
                         "meaning": f"Motor {j + 1} torque [N*m] = norm x {snap.action_scale:g}"})
        else:
            rows.append({"name": a, "used": used, "field": f"out.step_rate[{j}]",
                         "meaning": f"Motor {j + 1} step rate [micro-steps/s] = norm x {snap.action_scale:g} rad/s "
                                    f"x {snap.steps_per_rad:.4g} steps/rad. Sign = DIR pin."})
    return rows


# ----------------------------------------------------------------------------------------------- diagram
def io_diagram_svg(snap, title: str = "") -> str:
    """Engineering block diagram: sensor sources -> input channels -> policy -> outputs -> drivers.
    Channels the policy does not read are drawn dashed and grey."""
    rows = io_rows(snap)
    torque = snap.action_mode == "torque"
    sizes = "-".join(str(s) for s in snap.layer_sizes())
    hz = float(snap.meta.get("control_hz", 100.0))
    ink, muted, accent, line, paper = "#1f2733", "#8a94a6", "#e07a10", "#c9d0db", "#ffffff"
    row_h, top = 22, 64
    x_src, x_ch, x_pol, x_out, x_drv = 20, 150, 500, 730, 950
    pol_w = 190
    h = top + row_h * len(rows) + 40
    W = 1100
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
         'font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{h}" fill="{paper}"/>',
         f'<text x="20" y="28" font-size="16" font-weight="600" fill="{ink}">'
         f'{title or "bb8::compute_commands() - inputs and outputs"}</text>',
         f'<text x="20" y="48" fill="{muted}">Call every {1000.0 / hz:.3g} ms ({hz:g} Hz). Grey dashed = not used by '
         'this policy (pass any finite value, e.g. 0).</text>',
         '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
         f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ink}"/></marker></defs>']
    # source blocks (consecutive rows with the same source)
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1]["source"] == rows[i]["source"]:
            j += 1
        y0, y1 = top + i * row_h + 2, top + (j + 1) * row_h - 4
        o.append(f'<rect x="{x_src}" y="{y0}" width="110" height="{y1 - y0}" rx="4" fill="#f4f6f9" '
                 f'stroke="{line}"/>')
        o.append(f'<text x="{x_src + 55}" y="{(y0 + y1) / 2 + 4}" text-anchor="middle" font-weight="600" '
                 f'fill="{ink}">{rows[i]["source"]}</text>')
        i = j + 1
    # channel rows + lines into the policy block
    pol_y0, pol_y1 = top + 2, top + len(rows) * row_h - 4
    pol_mid = (pol_y0 + pol_y1) / 2
    for r in rows:
        y = top + r["index"] * row_h + row_h / 2
        col = ink if r["used"] else muted
        dash = "" if r["used"] else ' stroke-dasharray="3,3"'
        o.append(f'<line x1="{x_src + 110}" y1="{y}" x2="{x_ch - 4}" y2="{y}" stroke="{line}"/>')
        o.append(f'<text x="{x_ch}" y="{y + 4}" fill="{col}" font-family="Consolas, Menlo, monospace" '
                 f'font-size="11.5">[{r["index"]:>2}] {r["name"]}</text>')
        o.append(f'<text x="{x_ch + 230}" y="{y + 4}" fill="{muted}" font-size="11">{r["unit"]}</text>')
        o.append(f'<line x1="{x_ch + 305}" y1="{y}" x2="{x_pol - 2}" y2="{y}" stroke="{col if r["used"] else line}"'
                 f'{dash} marker-end="url(#arr)"/>')
    # policy block
    o.append(f'<rect x="{x_pol}" y="{pol_y0}" width="{pol_w}" height="{pol_y1 - pol_y0}" rx="6" fill="#fff7ee" '
             f'stroke="{accent}" stroke-width="2"/>')
    for k, (txt, weight, size) in enumerate((("bb8::compute_commands()", 600, 12), (f"MLP {sizes}", 400, 11.5),
                                             (f"{len(_frame(snap))} inputs used" + (f", memory {_history(snap)}"
                                                                                    if _history(snap) > 1 else ""),
                                              400, 11.5), ("NaN/Inf -> valid=false", 400,
                                                                                        11.5))):
        o.append(f'<text x="{x_pol + pol_w / 2}" y="{pol_mid - 24 + k * 18}" text-anchor="middle" font-weight="{weight}" '
                 f'font-size="{size}" fill="{ink}">{txt}</text>')
    # outputs
    outs = output_rows(snap)
    for j, r in enumerate(outs):
        y = pol_mid - 60 + j * 60
        col = ink if r["used"] else muted
        o.append(f'<line x1="{x_pol + pol_w}" y1="{y}" x2="{x_out - 2}" y2="{y}" stroke="{col}" marker-end="url(#arr)"/>')
        o.append(f'<text x="{x_out}" y="{y - 4}" font-family="Consolas, Menlo, monospace" font-size="11.5" '
                 f'fill="{col}">{r["field"]}</text>')
        unit = "N*m" if torque else f"micro-steps/s (|max| {snap.action_scale * snap.steps_per_rad:,.0f})"
        o.append(f'<text x="{x_out}" y="{y + 12}" font-size="11" fill="{muted}">{unit}</text>')
        o.append(f'<line x1="{x_out + 190}" y1="{y}" x2="{x_drv - 2}" y2="{y}" stroke="{col}" marker-end="url(#arr)"/>')
        o.append(f'<rect x="{x_drv}" y="{y - 16}" width="130" height="32" rx="4" fill="#f4f6f9" stroke="{line}"/>')
        o.append(f'<text x="{x_drv + 65}" y="{y + 4}" text-anchor="middle" fill="{col}">Motor {j + 1} '
                 f'{"driver" if torque else "STEP / DIR"}</text>')
    y = pol_mid + 130
    for k, txt in enumerate(("out.norm[i] in [-1, 1]: feed back as prev_motor{i+1}_cmd",
                             "on the next call (0 on the first call).",
                             "out.valid == false: stop all motors.")):
        o.append(f'<text x="{x_out}" y="{y + 16 * k}" fill="{muted}" font-size="11">{txt}</text>')
    o.append("</svg>")
    return "\n".join(o)


# ----------------------------------------------------------------------------------------------- example
def example_main_cpp(snap, cfg: Optional[AppConfig] = None, basename: str = "bb8_policy_inference") -> str:
    torque = snap.action_mode == "torque"
    geo = _geometry(cfg)
    cutoff = geo.get("tilt_cutoff", 35.0)
    fill = []
    for r in io_rows(snap):
        n = r["name"]
        if n.startswith("imu_"):
            src = {"imu_roll_rad": "imu.roll", "imu_pitch_rad": "imu.pitch", "imu_yaw_rad": "imu.yaw",
                   "imu_gx_rads": "imu.gx", "imu_gy_rads": "imu.gy", "imu_gz_rads": "imu.gz",
                   "imu_ax_ms2": "imu.ax", "imu_ay_ms2": "imu.ay", "imu_az_ms2": "imu.az"}[n]
        elif n.startswith("enc") and n.endswith("_vel_rads"):
            src = f"enc.vel[{int(n[3]) - 1}]"
        elif n.startswith("enc") and n.endswith("_pos_rad"):
            src = f"enc.pos[{int(n[3]) - 1}]"
        elif n == "target_dx_m":
            src = "tgt_dx"
        elif n == "target_dy_m":
            src = "tgt_dy"
        else:
            src = f"prev_norm[{int(n[-5]) - 1}]"
        note = "" if r["used"] else "   // not used by this policy (any finite value)"
        fill.append(f"        in.{n:<16s} = {src};{note}")
    act = ("for (int i = 0; i < 3; ++i) set_motor_torque(i, out.torque_nm[i]);" if torque else
           "for (int i = 0; i < 3; ++i) set_step_rate(i, out.step_rate[i]);")
    hw_out = ("void set_motor_torque(int motor, float torque_nm) { (void)motor; (void)torque_nm; }  "
              "// TODO: current command" if torque else
              "void set_step_rate(int motor, float microsteps_per_s) {\n"
              "    // TODO: STEP frequency = |microsteps_per_s|, DIR pin = (microsteps_per_s >= 0).\n"
              "    // If a wheel turns the wrong way, invert its DIR here (and its encoder sign above).\n"
              "    (void)motor; (void)microsteps_per_s;\n}")
    return f"""// example_main.cpp - minimal control loop around the exported BB-8 policy.
// Generated {_dt.datetime.now():%Y-%m-%d %H:%M} by BB-8 RL Suite. Read IMPLEMENTATION_GUIDE.md first.
//
// Build (any C++11 compiler, no other dependencies):
//   g++ -std=c++11 -O2 example_main.cpp {basename}.cpp -o bb8_loop
//   ./bb8_loop 500        // run 500 control cycles with the stub sensors below, then stop
//
// Replace the four functions marked TODO with your hardware code. Everything else can stay as it is.
#include "{basename}.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {{

// ------------------------------------------------------------------ hardware: replace these (TODO)
struct Imu {{ float roll, pitch, yaw, gx, gy, gz, ax, ay, az; bool ok; }};

Imu read_imu() {{
    // TODO: read your IMU. Angles in rad (ZYX Euler), rates in rad/s, acceleration in m/s^2, head frame
    // (x forward, y left, z up). A level robot at rest reads roughly (0,0,0, 0,0,0, 0,0,9.81).
    return Imu{{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 9.81f, true}};
}}

bool read_wheel_angles(float angle_rad[3]) {{
    // TODO: read the three magnetic encoders (e.g. AS5600 raw * 2*pi/4096), motor 1..3 in policy order.
    // Multiply by -1 if an encoder counts the other way than its motor turns for a positive command.
    for (int i = 0; i < 3; ++i) angle_rad[i] = 0.f;
    return true;
}}

{hw_out}

void stop_all_motors() {{
    // TODO: disable the drivers (EN pin high on TMC2208) or command 0.
}}

// ------------------------------------------------------------------ helpers (keep)
float wrap_pi(float a) {{ return std::atan2(std::sin(a), std::cos(a)); }}

struct Encoders {{                       // speed from the angle difference, like the training simulator
    float prev[3] = {{0, 0, 0}}, unwrapped[3] = {{0, 0, 0}}, vel[3] = {{0, 0, 0}}, pos[3] = {{0, 0, 0}};
    bool first = true;
    void update(const float ang[3], float dt, float alpha = 0.5f) {{
        for (int i = 0; i < 3; ++i) {{
            if (first) prev[i] = unwrapped[i] = ang[i];
            const float d = wrap_pi(ang[i] - prev[i]);
            prev[i] = ang[i];
            unwrapped[i] += d;
            vel[i] = first ? 0.f : alpha * d / dt + (1.f - alpha) * vel[i];
            pos[i] = wrap_pi(unwrapped[i]);
        }}
        first = false;
    }}
}};

}}  // namespace

int main(int argc, char** argv) {{
    const long cycles = argc > 1 ? std::atol(argv[1]) : -1;          // -1 = run until stopped
    bb8::reset_history();                                            // policies with memory start fresh
    if (!bb8::policy_selftest()) {{                                    // compiled math == trained network?
        std::fprintf(stderr, "policy_selftest failed - wrong compiler flags or corrupted export\\n");
        return 1;
    }}
    const float dt = 1.0f / bb8::kControlHz;
    const float tilt_cutoff = {float(cutoff):.1f}f * 3.14159265f / 180.f;      // stop beyond this tilt [rad]
    Encoders enc;
    float prev_norm[3] = {{0.f, 0.f, 0.f}};                          // last out.norm, fed back as input
    float tgt_dx = 0.f, tgt_dy = 0.f;                                // TODO: odometry target error (see guide)

    auto next = std::chrono::steady_clock::now();
    for (long k = 0; cycles < 0 || k < cycles; ++k) {{
        next += std::chrono::microseconds(static_cast<long>(1e6f * dt));
        const Imu imu = read_imu();
        float ang[3];
        if (!imu.ok || !read_wheel_angles(ang)) {{ stop_all_motors(); std::fprintf(stderr, "sensor error\\n"); return 2; }}
        enc.update(ang, dt);

        bb8::SensorInput in;
{chr(10).join(fill)}

        const bb8::MotorOutput out = bb8::compute_commands(in);
        const float tilt = std::acos(std::fmax(-1.f, std::fmin(1.f, std::cos(imu.roll) * std::cos(imu.pitch))));
        if (!out.valid || tilt > tilt_cutoff) {{                         // NaN sensor value or fallen over
            stop_all_motors();
            std::fprintf(stderr, "safety stop: valid=%d tilt=%.1f deg\\n", out.valid ? 1 : 0, tilt * 57.2958f);
            return 3;
        }}
        {act}
        for (int i = 0; i < 3; ++i) prev_norm[i] = out.norm[i];

        if (k % 100 == 0)
            std::printf("t=%.2fs  norm = %+.3f %+.3f %+.3f\\n", k * dt, out.norm[0], out.norm[1], out.norm[2]);
        std::this_thread::sleep_until(next);                         // fixed rate: the policy was trained at it
    }}
    stop_all_motors();
    return 0;
}}
"""


# ----------------------------------------------------------------------------------------------- guide text
def _fmt_sat(x: float) -> str:
    return "-" if x == float("inf") else f"±{x:.3g}"


def guide_markdown(snap, cfg: Optional[AppConfig] = None, basename: str = "bb8_policy_inference",
                   with_files: bool = True, with_diagram: bool = True) -> str:
    if not _is_robot_policy(snap):
        return ("# This policy is a stepper-bench policy\n\nIts inputs are not the robot's sensors. Use *Stepper Bench "
                "-> Export for the Jetson (C)*, which writes the matching C code and runner, instead of this export.\n")
    torque = snap.action_mode == "torque"
    hz = float(snap.meta.get("control_hz", 100.0))
    sizes = snap.layer_sizes()
    macs = sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))
    params = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
    geo = _geometry(cfg)
    used = [r for r in io_rows(snap) if r["used"]]
    unused = [r["name"] for r in io_rows(snap) if not r["used"]]
    src = snap.meta.get("source", "policy")
    steps = snap.meta.get("timesteps")
    L: List[str] = []
    a = L.append
    a("# Using the exported BB-8 policy in your own C++ code\n")
    a(f"Generated {_dt.datetime.now():%Y-%m-%d %H:%M} for `{src}`" + (f" ({steps:,} training steps)" if steps else "")
      + f". Network {'-'.join(map(str, sizes))} (tanh), {snap.n_obs} inputs, {snap.n_act} outputs, "
      f"**{hz:g} Hz** ({'torque' if torque else 'velocity / step-rate'} mode).\n")
    if with_files:
        a("## Files\n")
        a("| File | What it is |\n|---|---|")
        a(f"| `{basename}.h` / `.cpp` | The policy. C++11, only `<cmath>`, no heap, thread-safe. Add both to your build. |")
        a(f"| `{EXAMPLE_FILE}` | Complete control loop: replace four hardware functions and it runs. |")
        a(f"| `{DIAGRAM_FILE}` | Block diagram of the inputs and outputs below. |")
        a(f"| `{GUIDE_FILE}` | This guide. |\n")
        if with_diagram:
            a(f"![inputs and outputs]({DIAGRAM_FILE})\n")
    a("## The short version\n")
    a("```cpp")
    a(f'#include "{basename}.h"')
    a("")
    a(f"// every {1000.0 / hz:g} ms (bb8::kControlHz):")
    a("bb8::SensorInput in;                  // all fields default to 0")
    a("in.imu_roll_rad  = ...;               // fill every input listed in 'Inputs' (units!)")
    a("...")
    a("in.prev_motor1_cmd = prev_norm[0];    // the previous call's out.norm")
    a("bb8::MotorOutput out = bb8::compute_commands(in);")
    a("if (!out.valid) { stop_all_motors(); }            // a NaN/Inf input: never drive on bad data")
    if torque:
        a("else for (int i = 0; i < 3; ++i) set_torque(i, out.torque_nm[i]);")
    else:
        a("else for (int i = 0; i < 3; ++i) set_step_rate(i, out.step_rate[i]);   // micro-steps/s, sign = DIR")
    a("for (int i = 0; i < 3; ++i) prev_norm[i] = out.norm[i];")
    a("```\n")
    a("Three rules decide whether it works on the real robot:\n")
    a(f"1. **Same units, frames and signs as in the tables below.** The network never saw degrees, g or deg/s.")
    a(f"2. **A fixed {hz:g} Hz loop.** The policy learned the dynamics per step; a slower or irregular loop is a "
      "different robot to it.")
    a("3. **Feed the previous output back** (`prev_motor*_cmd`), and start with 0.\n")
    a("## Inputs\n")
    a(f"`compute_commands` / `compute_stepper_commands` take all 20 channels so every export has the same interface. "
      f"This policy reads the **{len(used)}** marked *used*; the others may stay 0.\n")
    a("| # | Field | Unit | Used | Meaning | Where it comes from | Saturates at |")
    a("|---|---|---|---|---|---|---|")
    for r in io_rows(snap):
        a(f"| {r['index']} | `{r['name']}` | {r['unit']} | {'yes' if r['used'] else '-'} | {r['meaning']} | "
          f"{r['how']} | {_fmt_sat(r['saturates'])} |")
    a("\n*Saturates at*: inputs are multiplied by a fixed scale and clipped to ±10 inside the policy; beyond this "
      "value the network sees no difference.\n")
    a("## Outputs\n")
    a("`bb8::MotorOutput` (from `compute_commands`):\n")
    a("| Field | Meaning |\n|---|---|")
    a("| `valid` | `false` when an input or output was NaN/Inf. All commands are then 0: **stop the motors.** |")
    a("| `norm[3]` | Normalised command in [-1, 1]. Feed back as `prev_motor1..3_cmd` on the next call. |")
    if torque:
        a(f"| `torque_nm[3]` | Motor torque [N·m] = norm × {snap.action_scale:g} (`bb8::kActionScale`). |")
    else:
        a(f"| `rads[3]` | Wheel speed [rad/s] = norm × {snap.action_scale:g} (`bb8::kActionScale`). |")
        a(f"| `step_rate[3]` | Stepper rate [micro-steps/s] = rads × {snap.steps_per_rad:.6g} (`bb8::kStepsPerRad` = "
          f"200 × microsteps / 2π). STEP frequency = abs(value), DIR pin = sign. Max ±"
          f"{snap.action_scale * snap.steps_per_rad:,.0f}/s. |")
    masked = [r["name"] for r in output_rows(snap) if not r["used"]]
    if masked:
        a(f"\nMasked outputs ({', '.join(masked)}) are always 0.")
    a("\nMotor *i* is wheel *i*: same numbering as the encoders (`enc1..3`) and the wheel table below.\n")
    a("## Frames, signs and wheel numbering\n")
    a("* **Head frame**: x forward (the eye), y left, z up (right-handed). IMU values are in this frame; mount the IMU "
      "so its axes match, or rotate the readings in software before filling `SensorInput`.")
    a("* **Euler angles**: ZYX (yaw, then pitch, then roll). Roll positive = right side down, pitch positive = "
      "front down, yaw rate (`imu_gz_rads`) positive = turning counter-clockwise seen from above.")
    a("* **Wheel / encoder sign**: positive = the direction the wheel turns for a positive command. Check each motor "
      "once: command a small positive speed and confirm its encoder speed is positive. Flip the DIR or encoder sign "
      "per motor in *your* code if not.")
    a("* The app's *Wiring & sign check* (Tools -> Real-world verification examples, also a step of the hardware "
      "bring-up wizard) tests all of these signs on the real robot.")
    if geo:
        a(f"* **Wheel positions** (from the simulator at export time): zenith {geo['zenith']:g}° from the top, "
          f"ball radius {geo['ball_r'] * 1000:g} mm, wheel radius {geo['wheel_r'] * 1000:g} mm.\n")
        a("| Motor | Azimuth (from head x towards y) |\n|---|---|")
        for i, az in enumerate(geo["azimuths"]):
            a(f"| {i + 1} | {az:g}° |")
        a("")
    a("## The target inputs (only if used)\n")
    if any(r["name"].startswith("target_") for r in used):
        a("The policy was trained to stay at (or drive to) a point. On the robot that point comes from odometry:\n")
        a("1. Ball rotation from the wheel speeds: `w_rel = J⁻¹ · enc_vel` (J = omniwheel Jacobian, see README §4).")
        a("2. Ball velocity in the head frame: `vx = (gy - w_rel_y)·R`, `vy = -(gx - w_rel_x)·R`; rotate by yaw and "
          "integrate to x, y.")
        a("3. `e = target - (x, y)`, clip its length to 2 m, rotate into the heading frame: `dx = cos(yaw)·ex + "
          "sin(yaw)·ey`, `dy = -sin(yaw)·ex + cos(yaw)·ey`.\n")
        a("`deployment_jetson/jetson_control_loop.cpp` (struct `Odometry`) is a complete reference. To just balance "
          "in place, keep target = start point (0, 0).\n")
    else:
        a("This policy does not read `target_dx_m` / `target_dy_m`; leave them 0.\n")
    hk = _history(snap)
    if hk > 1:
        a("## Memory\n")
        a(f"This policy remembers the last **{hk} readings** (current one plus {hk - 1} older ones, "
          f"{1000.0 * (hk - 1) / hz:g} ms back). `compute_commands` / `compute_stepper_commands` keep that history "
          "inside the generated code, so you still pass only the current reading.\n")
        a("* Call `bb8::reset_history()` before you enable the motors (and after any pause), so old readings from "
          "before the pause are not used.")
        a("* The history is shared by the whole program: run one robot per program, from one thread.")
        a(f"* `policy_forward_safe` takes the stacked vector ({snap.n_obs} values: current reading first, then "
          "the older ones) if you manage the history yourself.\n")
    a("## Timing\n")
    a(f"* Call exactly every {1000.0 / hz:g} ms. Use an absolute-time sleep (`sleep_until`, `clock_nanosleep`) so "
      "errors do not add up.")
    a(f"* One call costs {macs:,} multiply-adds ({params:,} weights, {params * 4 / 1024:.1f} KB as float): well under "
      "0.1 ms on a Jetson Nano or a Cortex-M4/M7 with FPU.")
    a("* Read the sensors right before the call; a sample that is several cycles old is latency the policy did not "
      "train with (unless you trained with latency randomisation).\n")
    a("## Safety\n")
    cut = geo.get("tilt_cutoff", 35.0)
    a(f"* Stop the motors when `out.valid` is false, when a sensor read fails, and when the tilt exceeds "
      f"{cut:g}° (`acos(cos(roll)·cos(pitch))`). The policy cannot recover from beyond its training range.")
    a("* Run `bb8::policy_selftest()` once at start-up: it compares the compiled network with the output of the "
      "trained one for a stored test input (catches a wrong or mismatched build).")
    a("* First tests: robot held or on a stand, the step rate limited in your driver code (e.g. 20 % of the "
      "maximum), E-stop within reach.\n")
    a("## API reference\n")
    a("| Function | Use it when |\n|---|---|")
    a("| `MotorOutput compute_commands(const SensorInput&)` | Your own code (recommended). |")
    fn = "compute_motor_torques" if torque else "compute_stepper_commands"
    a(f"| `bool {fn}(20 floats, 3 or 6 output pointers)` | Positional version, used by the Jetson runner. "
      "Returns false on NaN/Inf. |")
    a("| `bool policy_forward_safe(const float* obs, float* act_norm)` | Only the network: `obs` = the "
      f"{snap.n_obs} values (the {len(_frame(snap))} *used* inputs in table order"
      + (f", for each of the last {_history(snap)} readings, newest first" if _history(snap) > 1 else "")
      + "), physical units; `act_norm` in [-1, 1]. |")
    a("| `bool policy_selftest(float tol = 1e-4f)` | Start-up check. |")
    a("| `extern \"C\" bb8_policy_forward_c / bb8_policy_selftest_c` | Calling from C, Python (ctypes) or another "
      "language. |\n")
    a("Constants: `kControlHz`, `kActionScale`, `kStepsPerRad`, `kNumPolicyInputs`, `kNumPolicyOutputs`, "
      "`kHeadCogOffsetX/Y`.\n")
    a("## Common mistakes\n")
    for m in ("Degrees instead of radians, deg/s instead of rad/s, g instead of m/s².",
              "IMU axes not matching the head frame (x forward, y left, z up), or roll and pitch swapped.",
              "Motors or encoders in a different order than wheel 1, 2, 3, or one of them with the opposite sign.",
              "Not feeding `out.norm` back as `prev_motor*_cmd`, or not starting it at 0.",
              f"Running the loop at another rate than {hz:g} Hz, or with large jitter.",
              "Compiling these two files with `-ffast-math`: the compiler may then drop the NaN/Inf checks, so a bad "
              "sensor value would no longer stop the robot.",
              "Using the policy for a robot whose geometry differs from the one it was trained on (ball, wheels, "
              "zenith angle): retrain, or at least train with parameter uncertainty."):
        a(f"* {m}")
    if unused:
        a(f"\n*Inputs this policy ignores:* {', '.join('`' + u + '`' for u in unused)}.")
    return "\n".join(L) + "\n"


def write_cpp_guide(snap, out_dir: str, cfg: Optional[AppConfig] = None,
                    basename: str = "bb8_policy_inference") -> Dict[str, str]:
    """Write the guide, the example program and the diagram next to the exported .h/.cpp. Returns their paths."""
    os.makedirs(out_dir, exist_ok=True)
    files = {"guide": os.path.join(out_dir, GUIDE_FILE), "example": os.path.join(out_dir, EXAMPLE_FILE),
             "diagram": os.path.join(out_dir, DIAGRAM_FILE)}
    with open(files["guide"], "w", encoding="utf-8") as f:
        f.write(guide_markdown(snap, cfg, basename))
    if _is_robot_policy(snap):
        with open(files["example"], "w", encoding="utf-8") as f:
            f.write(example_main_cpp(snap, cfg, basename))
        with open(files["diagram"], "w", encoding="utf-8") as f:
            f.write(io_diagram_svg(snap))
    else:
        files.pop("example")
        files.pop("diagram")
    return files


__all__ = ["write_cpp_guide", "guide_markdown", "example_main_cpp", "io_diagram_svg", "io_rows", "output_rows",
           "GUIDE_FILE", "EXAMPLE_FILE", "DIAGRAM_FILE"]
