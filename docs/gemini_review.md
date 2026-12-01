# Review of the Gemini branch + improvement plan

Branch reviewed: `feature/wizard-com-offset-ux-overhaul` (one commit, `5f6e562`, on top of `9c55b28`).
It is now merged into `claude/relaxed-faraday-suue9c`, together with the fixes and additions below.

## 1. What the branch added (and what is good about it)

| Area | Addition | Verdict |
|---|---|---|
| Physics | Nominal **head CoM offset** (`head_cog_offset_x/y_m`) in the config, MJCF inertial and `head_cog` site | Good: real heads are never centred (battery, Jetson). JSON round-trip and presets keep it. |
| Classical controller | `tilt_offset_x/y`: balances around the static lean that the offset needs | Good: without it the teacher drives away continuously. |
| Terrain | **Ground slope** randomization (`terrain.ground_tilt_deg`) | Good idea, but it did not work with rough ground (see 2.1). |
| Wizard | 8-step *Setup & Training Wizard* with criteria → config mapping, CoM pad, live preview, session files (`.bb8wizard.json`) | Good: a clear guided path from robot to trained policy. |
| C++ export | `policy_forward_safe` (NaN/Inf check), `policy_selftest`, typed `SensorInput` / `MotorOutput` | Good, but the robot runners did not use it (see 2.2). |
| UI | Theme overhaul, config search box, viewport quick bar with overlay pills | Good. One unsupported style property (see 2.5). |
| Tests | `tests/test_wizard_and_com.py` (6 tests) | Good coverage, but it needs pytest (not in requirements) and wrote to the user's real settings. |

## 2. Problems found, and what was done

| # | Problem | Severity | Status |
|---|---|---|---|
| 2.1 | **Slope + rough ground**: only the flat floor plane was tilted, the heightfield and obstacles stayed level, so with *Procedural Rough Ground* on (the real-world preset) the slope did nothing. The spawn height also used a plane formula: the ball started 2.6 mm *inside* the heightfield. | High (trained on the wrong physics) | **Fixed**: every `ground_*` / `obst_*` surface rotates about the origin; spawn height comes from a ray cast (`mj_ray`). Test: no penetration, contact with the heightfield, ball rolls downhill. |
| 2.2 | **NaN safety stopped at the export**: `compute_stepper_commands` turned a NaN sensor value into speed 0 and the Jetson runner kept driving as if all was fine. | High (real robot) | **Fixed**: the RL *and* classical C++ entry points return `bool`; the Jetson runner stops the motors on `false`, on non-finite sensor values or a non-finite tilt. Test compiles the runner with `-Werror` and checks NaN → `false`, outputs 0. |
| 2.3 | **Preset buttons** (Ideal / Mild / Real-World / Aggressive) overwrote every randomization setting without asking. | Medium | **Fixed**: confirmation dialog. |
| 2.4 | **Push-recovery mission** was identical to *Balance* (same config). | Medium | **Fixed**: push-recovery always enables pushes, at least 6 N and 1.5× the tier force, 0.6× the interval. Test added. |
| 2.5 | QSS `opacity` on disabled buttons: Qt style sheets do not support it (warning, no effect). | Low | **Fixed**: removed (muted text colour remains). |
| 2.6 | Wizard *Ball mass* replaced the ball-mass randomization with a constant. | Medium (silently less robust) | **Fixed**: the whole distribution moves to the new nominal, its range is kept. Test added. |
| 2.7 | Local variable `pg` shadowed the `pyqtgraph` module in the randomization tab. | Low (latent bug) | **Fixed**: renamed. |
| 2.8 | Two wizards with similar names (*Setup & Training* vs *Hardware bring-up*). | Low (confusing) | **Fixed**: *Training setup wizard (simulator)* and *Hardware bring-up wizard (real robot)*. |
| 2.9 | Tests need `pytest`, which was not in `requirements.txt`; the offscreen UI test wrote to the user's real app settings. | Low | **Fixed**: pytest added; test runs in Qt test mode. |
| 2.10 | Single ~2 500-line commit by an author named "Antigravity" mixing physics, UI and export. | Process | Note for next time: one commit per feature makes review and rollback possible. |

## 3. Added in this round (your requests)

* **Parameter uncertainty (±%)** — *Training tab → Parameter uncertainty* and *Wizard step 5 → group 6*.
  On a chosen share of episodes every physical value you set is shifted by a random ±% (independently per
  value): ball/wheel/head sizes and masses, zenith and wheel mounting angles, head CoM, motor data, and the centre
  of every randomization range. Timing, rewards and observations are untouched.
  * **Changeable while training runs** (sent to all training environments immediately, a pink marker appears on
    the plots), or **scheduled**: "start after N steps", so the policy first learns the nominal robot.
  * Off-geometry option: keep sizes/angles fixed and only perturb masses, motors and ranges (no model rebuilds).
  * Cost: a geometry change rebuilds the model (~32 ms per perturbed episode; small) — the real cost is that the
    task is harder, so it needs more steps to converge. Expect noticeably longer training; raise
    `total_timesteps` when you use it.
  * The GUI viewport always shows *your* numbers; evaluation uses the uncertainty when it is on.
* **More realism (accuracy) options**, in the randomization tab, the presets and the wizard:
  * **IMU mounting tilt** — the board is never perfectly level: a constant attitude/accelerometer offset per episode.
  * **Stale sensor samples** — I²C hiccups: sometimes the IMU/encoder values are the previous sample again.
  * **Control-loop timing jitter** — sometimes a control tick takes one physics step more or less.
* **Head shape**: radius (½ width), dome height, lower (cylindrical) part height, extra gap above the ball and
  measured inertia Ixx/Iyy/Izz (0 = estimate). Robot tab and wizard step 2. Impossible inertia values are rejected
  with a clear message.
* **No autostart**: the simulation starts paused; press **▶ Run Sim** (or Space).

## 4. Improvement plan (not done yet), in order of value for accuracy

1. **Observation history (frame stacking or a small GRU).** With parameter uncertainty the robot is slightly
   different every episode. A policy that sees only the current sample cannot tell *which* robot it is on; with
   the last ~5–10 observations it can (implicit system identification). This is the single biggest step for
   sim-to-real accuracy. Needs: env wrapper, ONNX/C++ export of the stacked input, Jetson runner buffer.
2. **Evaluate on nominal *and* perturbed conditions** and pick the "best" model on the worse of the two, so a
   policy that only works on the exact nominal robot is never exported.
3. **Sensitivity report**: sweep each parameter ±x % one at a time with the trained policy and plot success rate
   and drift. Shows which values you must *measure* precisely (likely: head CoM height, ball radius, zenith angle)
   and which do not matter.
4. **Automatic uncertainty ramp (ADR-style)**: raise the uncertainty % automatically while the success rate stays
   above a threshold, lower it when it collapses — no manual scheduling needed.
5. **Teacher on slopes and the aggressive preset**: the classical controller has no integral action, so on a 5°
   slope it drifts (measured 0.70 m with the real-world preset) and it falls in 2 of 8 aggressive-preset runs.
   The behaviour-cloning warm start inherits that. Add a slow integral / slope estimate to the teacher.
6. **Use measured data to set the ranges**: the verification catalog and the stepper bench already produce
   measurements (motor torque curve, latency, fall time); feed the fitted values + their uncertainty straight into
   the config instead of guessed ranges.
7. **Split `setup_wizard.py`** (≈1 800 lines) into one module per page; add a schema version to wizard session
   files so old sessions keep loading after config changes.
8. **Continuous integration**: run `tests/test_smoke.py`, the pytest file and the offscreen GUI test on every push.

## 5. How the changes were checked

* `python tests/test_smoke.py` — 24 tests incl. new ones for uncertainty, slope + heightfield, IMU mount / stale
  samples / loop jitter, head shape, Jetson runner compile + NaN stop.
* `python -m pytest tests/test_wizard_and_com.py` — Gemini's 6 tests + push-recovery; the UI test now also drives
  the new wizard widgets (head shape, realism spins, live uncertainty) and checks that the sim stays paused.
* `QT_QPA_PLATFORM=offscreen python tests/test_gui_offscreen.py` — sim does not autostart; uncertainty scheduled at
  512 steps switches on during a real training run (log + plot marker).
* `python tests/test_arduino_sketch.py`, `python main_gui.py --self-test`.

Nothing here has been tested on the real robot yet.
