# BB-8 RL Suite & Deployment Studio

A 100 % local, native desktop application (PySide6 + MuJoCo + Gymnasium + Stable-Baselines3 + ONNX)
for **simulating, training, validating and exporting** reinforcement-learning balance policies for a
custom **head-balancing spherical robot** (a BB-8-style ballbot where *all* electronics and actuation
live in the head that balances on top of the ball), and **deploying** them on an **NVIDIA Jetson Nano**.

No web server, no browser, no TensorBoard: everything (3D viewport, plots, editors, exporters) is a
native Qt widget.

![The app: settings, the robot balancing in the 3D view (classical controller), live telemetry](docs/img/app/main_3d_view.png)

<table>
<tr>
<td width="50%"><img src="docs/img/app/training_banner.png" alt="Training running: banner with progress, curves with the randomisation timeline"><br><sub>A training run: banner with progress and time left, the settings it uses outlined, curves with the randomisation timeline.</sub></td>
<td width="50%"><img src="docs/img/app/training_console.png" alt="Training console: one card per training agent, live tilt chart, event feed"><br><sub>Training console: what every training agent is doing, without 3D rendering.</sub></td>
</tr>
</table>

Screenshots are taken from the app itself (Linux, software OpenGL, dark theme); see the sections below for more.

---

## Contents

1. [System architecture](#1-system-architecture)
2. [Installation & quick start](#2-installation--quick-start)
3. [Using the desktop app](#3-using-the-desktop-app)
4. [Physics model (what is simulated and how)](#4-physics-model)
5. [Domain randomisation, terrain & disturbances](#5-domain-randomisation-terrain--disturbances)
6. [Observation / action interface (sim ⇄ hardware contract)](#6-observation--action-interface)
7. [Training: classical teacher → behaviour cloning → PPO + curriculum](#7-training)
   - [7b. Training the stepper bench (and your own PPO)](#7b-training-the-stepper-bench)
   - [7c. Head only on a tilting board (physical test)](#7c-head-only-on-a-tilting-board-physical-test)
8. [Export suite](#8-export-suite)
9. [Jetson Nano deployment guide](#9-jetson-nano-deployment-guide)
   - [9b. Stepper bench: one motor + encoder](#9b-stepper-bench-one-motor--encoder)
     - [Bench runner command line](#bench-runner-command-line-bench_policy_runner-on-the-jetson)
   - [9c. Controlling the robot from the app (agent + Robot tab)](#9c-controlling-the-robot-from-the-app)
   - [9d. Hardware bring-up wizard](#9d-hardware-bring-up-wizard)
10. [Real-world verification examples](#10-real-world-verification-examples)
11. [Plugins (add-ons)](#11-plugins-add-ons)
12. [Testing](#12-testing)
13. [Engineering compromises & known limitations](#13-engineering-compromises--known-limitations)

Review of the Gemini branch and the improvement plan: [`docs/gemini_review.md`](docs/gemini_review.md).
Visual review of the app (fixes, improvements, start window, training banner): [`docs/ui_visual_overview.md`](docs/ui_visual_overview.md).

What is new in this version (details in the sections linked): **head only on a tilting board** (§7c) ·
**reward functions over time** as CSV, one column per function (§8) · **project files** (`.bb8proj`, the setup is saved
per file, not per PC) · **undo / redo** of settings and **changed-from-default markers** · a **training queue** ·
a **training console** view (live data of every training agent without 3D rendering) · **robustness schedule**
(each randomisation switches on at its own time) with a timeline of when it happened · **progress reward** and a
**stagnation penalty** · **observation memory** (the policy sees the last k readings) · best model chosen on the
exact **and** the shifted robots · **automatic parameter uncertainty** · classical controller with an **integral
term** · **sensitivity report** · **robot log vs. simulator** comparison · CI and a pinned dependency file.

---

## 1. System architecture

```
                         ┌───────────────────────────── main_gui.py (PySide6 / Qt6) ─────────────────────────────┐
                         │ Toolbar: View [3D | Grid | Headless | Console] · Model [Rig | BB-8 | Import] · Theme · │
                         │          CPU-% governor · RAM ceiling · ⛔ Reset & Kill Workers (ESC)                  │
                         │ ┌ Config dock ─────────┐ ┌ Central ──────────────────────┐ ┌ Telemetry dock ────────┐ │
                         │ │ Robot geometry       │ │ MjViewport (MuJoCo GL → QImage)│ │ PyQtGraph live plots   │ │
                         │ │ Randomization (C/U/N)│ │  or GridViewer (≤8 agents)     │ │ Training curves        │ │
                         │ │ Terrain & pushes     │ │  or Headless placeholder       │ │ Log                    │ │
                         │ │ Episode & target     │ ├────────────────────────────────┤ └────────────────────────┘ │
                         │ │ Network & training   │ │ Timeline scrubber ⇄ plot cursor│                            │
                         │ │ Inspector + XML edit │ └────────────────────────────────┘                            │
                         │ └──────────────────────┘                                                               │
                         └──────┬────────────────────────────┬───────────────────────────────┬────────────────────┘
                                │ in-process (interactive)   │ mp.Queue / Events (spawn)     │ exports
                                ▼                            ▼                               ▼
 config_and_distributions.py   bb8_gym_env.py         rl_onnx_cpp_engine.py              .onnx  .cpp/.h  .csv  .zip
 ├ DistributionParameter        ├ BB8BalanceEnv        ├ training_worker_main  ──► SB3 PPO/SAC
 ├ AppConfig dataclasses        │  (stepper, IMU,      │   ├ SubprocVecEnv × N  ──► BB8BalanceEnv × N
 ├ OBS/ACTION channel spec      │   slip, pushes,      │   ├ GovernorCallback: pause/resume/stop, auto-save,
 ├ JSON + bundle ZIP            │   waypoints, falls)  │   │  best-model ONNX export, RAM ceiling, frames→grid
 └ Dark/Light stylesheets       └ ValidationRigSim     ├ PolicySnapshot (framework-neutral actor)
                                         ▲             ├ cold-start initial_policy.onnx (tanh, ortho/Xavier)
 mjcf_generator.py ──────────────────────┘             ├ hand-built ONNX graph + onnxruntime verification
 ├ parametric BB-8 MJCF (zenith 31°→40°+)              └ zero-dependency C++ generator
 ├ validation rig MJCF
 ├ dented/non-spherical ball mesh            deployment_jetson/
 ├ terrain layers (tiles, hfield, walls,     ├ arduino_nano33iot_imu_i2c/*.ino   (LSM6DS3 + Mahony, I2C slave 0x42)
 │  ramps, bumps, stairs, obstacle arena)    ├ jetson_control_loop.py            (ONNX Runtime / C++ .so / SIL)
 └ MJCF/URDF/STL/OBJ importer + binder       ├ jetson_control_loop.cpp           (SCHED_FIFO, UART VACTUAL or STEP/DIR)
                                             ├ CMakeLists.txt · robot_hw_config.json
```

| File | Responsibility |
|---|---|
| `config_and_distributions.py` | `DistributionParameter` (Constant / Uniform / Normal + clamping), every config dataclass, observation/action channel spec (single source of truth for ordering, units, normalisation), JSON & experiment-ZIP serialisation, Dark/Light themes |
| `mjcf_generator.py` | Procedural MJCF: BB-8 ballbot, validation rig, dented sphere mesh, terrain, importer, omniwheel geometry/Jacobian |
| `bb8_gym_env.py` | Gymnasium env with full domain randomisation, stepper/TMC2208 model, IMU noise+drift, pushes, falls, waypoints; `ValidationRigSim` |
| `rl_onnx_cpp_engine.py` | Cold-start ONNX, ONNX/C++ exporters, SB3 bridge, behaviour-cloning warm start (+DAgger, critic warm-up), curriculum, evaluation-based best model, training worker, process-tree governor |
| `classical_controller.py` | Pole-placement balance controller using only robot-measurable signals: baseline, RL teacher, hardware fallback; exports to the same C++ API (numpy-only, ships to the Jetson) |
| `plugins.py`, `plugins/` | Add-on system (reward terms, step/reset hooks, scene XML, controllers, GUI panels) + 5 example plugins |
| `verification_examples.py`, `VERIFICATION.md` | 12 quick real-world experiments with simulator predictions, comparison and parameter identification |
| `deployment_package.py` | One-click Jetson package with a `robot_hw_config.json` generated from the simulator config |
| `stepper_bench.py`, `bench_panel.py` | Bare stepper + encoder bench: synchronous stepper model (missed steps / stall), AS5600 model, test profiles, live Arduino link, comparison & identification |
| `deployment_jetson/arduino_stepper_bench/` | Arduino sketch for the bench (TMC2208 STEP/DIR + AS5600), same profiles as the simulator |
| `tools/fake_bench_arduino.py` | Virtual bench Arduino (serial pty) answering with the simulation - try the bench without hardware |
| `gui_addons.py` | Tooltips, overlays, camera presets, screenshot/video export, verification & plugin dialogs, C++ export dialog and guide viewer, help |
| `start_window.py` | Start window: new model / wizard / bench, and the saved-session browser (icons and details views, preview, rename, delete) |
| `cpp_guide.py` | Implementation guide for an exported C++ policy: Markdown guide, example control loop, input/output diagram |
| `deployment_jetson/jetson_agent.py`, `robot_link.py`, `robot_panel.py` | Robot agent on the Jetson (fixed command set, access key, safety stop on disconnect), its client, and the *Robot (Jetson)* tab: upload, start/stop, prompts, live telemetry, E-STOP; plus a simulated robot on the PC |
| `setup_wizard.py` | *Training setup wizard (simulator)*: robot, head CoM offset and shape, robustness criteria, parameter uncertainty, reward, training and export in 8 steps; sessions saved as `.bb8wizard.json` |
| `bringup_wizard.py` | Step-by-step hardware bring-up (bench → sensors → motors → first balance) with automatic test runs, PASS/CHECK and saved progress |
| `arduino_tools.py`, `hardware_widgets.py` | Arduino port detection, sketch upload via `arduino-cli`, wiring diagrams (bench and robot) |
| `bench_rl_env.py`, `bench_rl_panel.py` | Reinforcement-learning tasks on the stepper bench (turn to target angles / follow speeds without losing steps), baselines, closed-loop run on the real bench; the *Train this bench* section of the Bench tab |
| `bench_c_export.py`, `deployment_jetson/bench_jetson/` | Trained bench network as plain C + a JETGPIO program that runs it closed loop on the Jetson Nano (TMC2208 STEP/DIR/EN/MS, AS5600 over I²C); `your_driver_fixed/` = the corrected TMC2208_Driver.c/.h |
| `diy_ppo/` | Kit to train your own PPO on the bench: `stepper_bench.xml` (+ rig and robot XML), PPO from scratch, Stable-Baselines3 version, XML-only env |
| `friendly_errors.py`, `render_setup.py` | Plain-language error messages; software OpenGL fallback for the 3D view |
| `main_gui.py` | The desktop application (`--self-test` for headless verification, `--fresh` for factory defaults); the main window is split over `gui_widgets.py` (viewport, grid, plots, spin boxes), `gui_project.py` (project files, start window), `gui_training.py` (training, banner, queue), `gui_export.py` (exports) and `gui_settings_history.py` (undo / redo, changed markers) |
| `project.py` | Project files (`.bb8proj`): the whole robot + training setup in one file, with format and schema version |
| `training_queue.py` | Training queue (stored in `workspace/training_queue.json`) and its dialog |
| `training_console.py` | *Training console* view: one card per training agent, live tilt chart, event feed |
| `sensitivity.py` | Sensitivity report: one value at a time ±x %, which measurements matter |
| `head_board_env.py`, `head_board_panel.py` | Physical test "head only": the head on its omniwheels on a tilting board (simulation, both tasks and reward functions, encoder odometry, baselines, evaluation) and its *Head test* tab |
| `reward_export.py` | Reward functions over time as CSV (every function, its running sum and its terms) |
| `replay.py` | Robot run log vs. simulator: replay the logged wheel commands, measure the prediction error, find the value that explains the gap |
| `wizard_logic.py`, `wizard_widgets.py` | The pure-Python part of the setup wizard (criteria, sessions) and its small widgets, split out of `setup_wizard.py` |
| `deployment_jetson/` | Arduino firmware, Jetson Python & C++ runners, CMake, hardware config |
| `tests/` | Headless smoke tests + scripted end-to-end GUI exercise |

---

## 2. Installation & quick start

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

`requirements.txt` holds minimum versions. To get exactly the versions the suite was last tested with, use
`requirements-lock.txt` instead (on Linux install the CPU build of PyTorch first to skip the CUDA download:
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`).

```bash
python main_gui.py
```

Useful flags: `--mode single|grid|headless|console`, `--workspace PATH`, `--config my_robot.bb8proj` (older
`.json` presets open too).

On first start the app creates `./workspace/` and — because no `.onnx` exists yet — writes
`workspace/initial_policy.onnx` (+ `.json`), a tanh network with orthogonal (or Xavier) weights.
Training is initialised **from these exact weights**, so every run starts from a valid, inspectable ONNX file.

The app opens with a **start window**: a new BB-8 model, the training setup wizard, the stepper bench, or a
saved session from the session browser (see §3). The simulation starts **paused**: press **▶ Run sim** (or Space)
when you want it to run.
New here? *File → Training setup wizard (simulator)* (Ctrl+Shift+W) walks through robot, robustness and
training step by step.

> **Linux without a display / remote CI:** `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU) with
> `QT_QPA_PLATFORM=offscreen`. On normal desktops nothing needs to be set.

Quick check that everything is installed correctly: `python main_gui.py --self-test` (physics, exports and a
short multi-process training run).

---

## 3. Using the desktop app

**Small screens**: the window never opens larger than the screen's free area (taskbar excluded) and maximises on
screens below 1400 × 860 (e.g. a 1366 × 768 laptop, or 1920 × 1080 at 125 % scaling); it can be made as small as
about 880 × 650. Dialogs (setup wizard, hardware bring-up, start window...) are kept inside the free area too; the
settings tabs scroll.

### Start window
<img src="docs/img/app/start_window.png" alt="Start window with the session browser" width="760">

Shown when the app opens (checkbox *Show this window when the app starts*; *File → Start window…*, Ctrl+Shift+N,
brings it back; `--no-start-window` skips it once).

* **New** – *New BB-8 model* (factory defaults), *Training setup wizard*, *Stepper bench*. **Open** – a
  project file, a configuration file or a session folder from anywhere.
* **Projects** – every `.bb8proj` in `workspace/projects/` and the recently used ones.
* **Saved sessions** – a file-manager view of every training run. Places: *Recent*, *Training sessions*
  (`workspace/sessions/`), *Stepper bench sessions*, *Wizard sessions*, *Configuration presets*, plus folders
  you add. *Icons* (a picture of the model, saved when a run starts or a session is saved) or *Details* (sortable:
  modified, progress, steps, episodes, recent survival, model). Search box. The right panel shows the selected
  session: progress bar, status (*finished* / *stopped at 42 %*), episodes, recent survival and falls, saved
  models, model and training settings.
* *Open* loads the session (▶ Start then continues from its last model); *Open and continue training* starts
  immediately. Double-click opens, F2 / right-click renames (stored in `session.json`), Del deletes (asks first).

### Projects (the setup belongs to a file, not to the PC)
*File → New / Open / Save project* (Ctrl+N / Ctrl+O / Ctrl+S, *Save as* Ctrl+Shift+S, *Recent projects*). A
`.bb8proj` file holds everything about the robot and its training (geometry, randomisation, robustness schedule,
rewards, network, training, uncertainty...) with a format and schema version; older files are migrated when they
are opened. What belongs to this PC (workspace folder, theme, view, CPU share) is not in the file. The title bar
shows the project name and `*` for unsaved changes; closing or opening another project asks first. Training runs
remember which project they belong to (shown in the start window). The app no longer restores "the last
configuration" by itself: it opens the start window.

<img src="docs/img/app/project_card.png" alt="Settings panel with the project card: trained model in this project, Simulate it / Continue training / Train new / Export" width="330" align="right">

**Does this project have a trained model?** The card at the top of the settings panel always says it:

* **✔ Trained model in this project** (green): the newest training session of this project for the selected
  model, when it was trained, how far (steps, finished or stopped), how long it lately survives, and whether the
  settings **changed since that training** (by tab, e.g. "Head test, Robot") or are exactly the ones it was
  trained on. Buttons: **▶ Simulate it** (the trained network drives the 3D view), **⟳ Continue training** (same
  session folder, from its last checkpoint, with the settings as they are now), **Train new**, **Export…**
  (`.onnx` + `.json`).
* **◐ No model saved with this project** (amber): this project has none, but the last network trained for this
  model type (another project, or before the first save) can still be simulated or trained further.
* **○ Not trained yet** (grey) and **● Training now** (orange, with *Stop training*).

Opening a project that has a trained model also asks right away: *Simulate it / Continue training / Just
open*. The start window marks projects with *✔ trained model* or *not trained yet*. A run started before the
project was first saved belongs to it once it is saved.

<br clear="right">

### Motor acceleration limit
<img src="docs/img/app/robot_settings.png" alt="Robot tab: masses, wheel encoders, motor data and the max wheel acceleration (changed values in blue)" width="330" align="right">

*Robot tab → Max wheel acceleration* (rad/s², default *no limit*): how aggressively a wheel's speed command may
change. Every control tick each command moves at most *limit × tick time* towards what the policy or classical
controller asks. The simulator, the Python and C++ Jetson runners (`max_wheel_accel_rads2` in
`robot_hw_config.json`, written by the Jetson package export) all apply the same rule, and the policy sees the
limited command as its previous command, so a network trained with a limit gets exactly that limit on the robot.
Lower = gentler and fewer lost steps, but slower reactions; retrain after changing it. In the simulator with full
randomisation and pushes the classical controller uses up to ~280 rad/s², balances with a 250 rad/s² limit, falls
in 1 of 3 runs at 120 and cannot balance at 60 (20 s runs). The stepper bench has the same setting as *Max acceleration* in *Train this bench* (and
`--max-accel` on the bench runner).

<br clear="right">

### Inputs & Outputs tab
<img src="docs/img/app/inputs_outputs.png" alt="Inputs and Outputs tab: one graph per policy input and output" width="330" align="right">

*Telemetry & Training dock → Inputs & Outputs*: one graph for every value the policy gets (all 20 observation
channels in physical units; inputs masked off in the Training tab are marked *not used*) and every value it
gives (the three motor commands), over the last 10 s of the 3D view. It only redraws while it is open.
<br clear="right">

### Settings: undo / redo and changed markers
Values change only by typing or clicking the arrows: the **mouse wheel never changes a value** (it scrolls the
panel instead), in every panel and dialog.

Every change in the settings panel can be undone (*Edit → Undo*, Ctrl+Z, or *↶ Undo* in each tab's bar; *Redo*
Ctrl+Y). A burst of changes (scrolling a spin box) is one step; *Reset this tab*, presets and dialog "apply"
actions are one step each. Settings that differ from the factory default have their label in **blue**; the
tooltip shows the default and the tab bar counts them. *Edit → Show only changed settings* lists them all.

### While training runs
A banner above the 3D view shows the phase (*Warm start*, *Training*), a progress bar, steps / total, steps per
second, the time left (smoothed over the last minute), time running, episodes, curriculum difficulty and the
last evaluation, with *Training console*, *Pause training* (frees the CPU; not the same as pausing the 3D
simulation) and *Stop training*. The window title shows `Training 42 %`. Everything
that belongs to the run being trained (the training groups in the settings, the plots tab) is outlined in the
banner colour. When the run ends the banner says how (*finished*, *stopped with an error*, *killed*) until
dismissed. Exports of a trained model are only enabled once a training run has produced one (*No trained model
yet* otherwise); the viewport badge says what drives the robot (*Classical controller (built in, not trained)*
by default).

<table>
<tr>
<td width="60%"><img src="docs/img/app/training_banner.png" alt="Training banner"></td>
<td width="40%"><img src="docs/img/app/training_progress.png" alt="Training progress plots with curriculum markers and the randomisation timeline"></td>
</tr>
<tr>
<td><sub>The banner above the 3D view while a run trains; the Training tab's groups are outlined in its colour.</sub></td>
<td><sub><i>Training Progress</i>: return, survival, tilt, difficulty (dashed lines: difficulty steps), and when each randomisation group switched on.</sub></td>
</tr>
</table>

**Training queue** (*Training tab → + Add to queue* / *Queue…*, *Tools → Training queue*): line up runs with
different settings or project files; they train one after another (e.g. overnight), each with the settings it
was queued with and its own session folder (incl. its own `best_policy.onnx`). *Stop training* pauses the queue;
the queue survives a restart of the app.

<img src="docs/img/app/training_queue.png" alt="Training queue dialog" width="640">

### Execution modes (toolbar → *View*)
| View | What happens |
|---|---|
| **3D view** | One environment rendered at up to 60 FPS. Left-drag rotate, right-drag pan, wheel/middle zoom, **double-click** selects a part (emissive magenta highlight + inspector), **Ctrl+click / Ctrl+drag** moves the live waypoint target. Space = pause/run. |
| **Agent grid (1–8)** | Up to 8 viewports showing the *actual training environments* streamed from the worker (~25 Hz, including each env's randomised geometry). Without a training run it says so (no demo robots that look like training). |
| **Console** | No 3D at all: one card per training agent (episode, time, live tilt bar, return, the random values drawn for this episode, *shifted robot* tag, how the previous episode ended), a live tilt chart of all agents and an event feed (falls grouped, evaluations, new best models, randomisation groups switching on, uncertainty changes). Light on the PC; the worker only sends this data while the console is open. |
| **Headless Turbo** | OpenGL rendering fully off in the GUI *and* the worker stops streaming frames — physics/training run as fast as the CPU allows. Plots/logs keep updating. |

### Hardware resource governor (status bar)
* **CPU limit** (25/50/75/100) → number of cores the training process tree is pinned to (`psutil.cpu_affinity`, inherited by every SubprocVecEnv worker) and `torch.set_num_threads`.
* **RAM ceiling** → monitored with `psutil` in both GUI and worker; exceeding it triggers an immediate checkpoint (and optionally pauses training: `resources.pause_on_ram_ceiling`).

### ⛔ ESC / "Reset & Kill Workers"
Immediately stops the simulation timer, **kills the whole training process tree** (psutil, children first), flushes and closes the IPC queues, releases every GL renderer, then asks whether to restore *all* parameters to factory defaults.

### When something goes wrong
* **Errors** are shown in plain language with *what to try* (e.g. "Serial port is busy - close the Arduino IDE
  Serial Monitor"); the full technical error is behind *Show Details…* and in the *Log* tab. Unexpected errors
  pause the simulation instead of closing the app.
* **3D view does not start** (Remote Desktop, virtual machine, old or missing graphics driver): the viewport shows
  the likely cause and a **Use software rendering (restart)** button (also *View → Use software rendering*). The
  3D view is then drawn on the CPU (Mesa: `opengl32sw.dll` from PySide6 on Windows, OSMesa / llvmpipe on Linux).
  Command line: `--software-gl` / `--hardware-gl`. Everything except the 3D view works without OpenGL.

### Model switcher
The model selected in the toolbar decides what the settings panel shows: its title says the model
(*Settings - Head only on tilting board*) and only that model's tabs are visible, its own tab first selected.

| Model | Tabs |
|---|---|
| BB-8, validation rig, custom import | Robot, Randomization, Terrain, Episode, Training, Inspector |
| Stepper bench | Bench (incl. its training), Inspector |
| Head only on tilting board | Head test (incl. training steps / parallel simulations), Robot (head geometry, motors), Inspector |

1. **Validation Rig** – one JK42HS40 + 58 mm multi-roller omniwheel spring-preloaded (default preload = head weight / 3 / cos θ) against a bearing-mounted test sphere. Use the *Motor command* slider (Robot tab) and watch encoder speed, torque vs. the speed-dependent torque limit, measured vs. predicted sphere speed and slip ratio.
2. **Parametric BB-8** – the main procedurally generated robot. Dragging the **zenith slider** (15°–60°) rebuilds wheel positions, axles, contact normals, motor mounts and the Jacobian instantly.
3. **Custom Import** – `.xml` (MJCF), `.urdf` (converted by MuJoCo, `package://` paths resolved), `.stl`/`.obj` (ASCII STL auto-converted; as a **visual head shell on the parametric robot** or a free body; mm or m units). In the *Inspector* tab bind **IMU body, ball body and up to 3 wheel joints**: an `imu` site + gyro/accelerometer/framequat sensors and `motor1..3` velocity actuators are injected, and the standard observation vector is built so any exported policy can drive it. Imported MJCF that contains the BB-8 names (e.g. a model exported by this app) runs with the full RL environment.

### Inspector & XML editor
Select in the tree or double-click in 3D → the part glows magenta (scene-level `emission`), its live
properties (body: mass / pos / ipos / inertia; geom: friction / size / pos / rgba) can be edited and are
**re-applied after every domain-randomisation reset**. The XML pane shows the selected element's MJCF;
*Apply XML & Recompile* splices it into the model and recompiles on the fly (*Edit full model XML* for
arbitrary edits, *Revert to procedural* to go back).

### Menus, presets & remembered settings
* **File** – *New / Open / Save / Save as project*, *Recent projects*, start window, load/save training sessions,
  **Export** submenu (ONNX, C++, CSV, bundle, **Jetson package**, **video**, screenshot).
* **Edit** – *Undo / Redo setting change*, *Show only changed settings*.
* **View** – modes, theme, **camera presets** (Follow, Front/eye view, Side, Top-down, Wheel close-up, Arena;
  Alt+1…6), **overlays** (push/wind force arrows, ball trail, CoG markers, velocity arrow, line to waypoint,
  contact points & forces), reset window layout.
* **Tools** – wizards, *Training queue*, *Sensitivity report*, *Compare robot log with simulator*, *Real-world
  verification examples*, *Plugin Manager*, plugin actions, open workspace.
* **Help** – Quick start (F1), keyboard & mouse shortcuts, about.
* Window layout, theme and recent projects are remembered on the PC; the robot and training setup lives in the
  project file. Every config tab has **Reset this tab**.
* Every field has a description (meaning, units, effect), shown as tooltip and in the **help area** at the bottom
  of the configuration dock for the field under the mouse or with focus. Lengths are entered in **mm** (stored in
  metres). Invalid input (e.g. hidden layers `64, abc`) is outlined in red and rejected instead of silently ignored.
* The viewport starts with the **classical controller** driving the robot, so BB-8 balances out of the box;
  pick *Behaviour-cloned*, *Best policy*, a plugin controller or any `.onnx` in *Interactive policy*.
* **F12** saves a 1920×1080 screenshot; *File → Export → Episode video* renders the recorded timeline to
  MP4 (bundled ffmpeg) or GIF.

### Timeline scrubber
Every interactive step records `qpos`, mocap and ~30 telemetry channels (IMU, encoder & command per
wheel, torques, reward, positions, slip, pushes, missed steps). Pause (or grab the slider) and drag: the 3D
view is restored to that instant (`mj_kinematics`) and a magenta cursor moves on all plots. *● Live*
restores the exact live state and continues.

---

## 4. Physics model

### Geometry (head frame, origin at ball centre)
Defaults: **50 cm ball** (R = 0.25 m, 2.0–3.0 kg randomised: an estimate for a hollow styrofoam
core with an epoxy/sawdust shell, so weigh yours and set *Randomization → Ball → Mass*), a 30 cm head
(BB-8 proportions), 2.2 kg head mass, 58 mm omniwheels. Each stepper sits on the **inner side of its wheel**
(its shaft points inward/up along +m<sub>i</sub>), tucked under the head plate.

**Head shape** (*Robot tab* and wizard step 2): radius (½ the width), dome height, height of the lower
cylindrical part, extra gap above the ball (all 0 = automatic BB-8 proportions), the nominal head CoM offset
(x/y) and, if you measured it (bifilar pendulum), the head inertia Ixx/Iyy/Izz about its CoM (0 = estimated from
mass and size; physically impossible values are rejected).

For wheel *i* with azimuth α<sub>i</sub> ∈ {0°,120°,240°} and zenith θ (31° now, 40° target):

* contact normal  n<sub>i</sub> = (sinθ cosα, sinθ sinα, cosθ),  contact point  p<sub>i</sub> = R n<sub>i</sub>
* drive direction t<sub>i</sub> = (−sinα, cosα, 0),  wheel axle  m<sub>i</sub> = n<sub>i</sub> × t<sub>i</sub> = (−cosθ cosα, −cosθ sinα, sinθ)
* wheel centre c<sub>i</sub> = (R + r<sub>i</sub>) n<sub>i</sub>
* no-slip transmission: **φ̇<sub>i</sub> = (R / r<sub>i</sub>) m<sub>i</sub> · ω<sub>rel</sub>**, ω<sub>rel</sub> = head-relative-to-ball angular velocity (head frame).
  `omniwheel_jacobian()` returns this 3×3 matrix J; the Jetson odometry uses J⁻¹.

### Two omniwheel fidelity levels (Robot tab → *Omniwheel model*)
| | **Virtual (default, RL)** | **Multi-roller contact** |
|---|---|---|
| Head–ball coupling | 3-DoF ball joint at ball centre | free head resting on the ball |
| Wheel | ideal transmission: MuJoCo `velocity` actuator **on the ball joint with 3-D gear (R/r<sub>i</sub>)·m<sub>i</sub>** – exactly the Jacobian above, integrated implicitly (`implicitfast`) | hinge hub + 2 staggered rows of passive rollers (hinge about rim tangent), sphere geoms in real frictional contact with the ball |
| Lateral roller friction | damping along roller directions on the ball-joint DoFs | roller hinge damping |
| Longitudinal grip / slip | traction limit μ<sub>i</sub>·N·r<sub>i</sub> on actuator force, slip flag, slipping encoder spins to command | contact friction |
| Rotor inertia | reflected `dof_armature` = J<sub>rotor</sub>·diag(JᵀJ) | hinge `armature` |
| Speed (1 core, 100 Hz control) | ~2.7–3.5 k control steps/s (500 Hz physics) | ~350 control steps/s: always simulated at ≤ 0.5 ms (0.25 ms for balls under 18 cm radius) |

Stock MuJoCo cannot orient anisotropic (orthotropic) friction in the contact frame, so the virtual model
reproduces omniwheel kinematics exactly and the roller model reproduces them through contacts. The
validation rig measures the roller model's transmission ratio within ≈5 % of R/r (roller envelope ripple).
The roller model needs the small step: its 2 g rollers have under 1 g of effective mass at the contact, and with
the stiff roller/ball contacts the head chatters and falls within a second at 2 ms. The step is reduced
automatically (the control rate stays 100 Hz), so the classical controller balances in both models.

### Stepper + TMC2208 model
* Velocity servo (stiff "stepper-like" `kv`) with **pull-out torque curve**: 0.41 N·m holding × supply-voltage
  scale, flat to the corner speed (15 rad/s), linearly down to 35 % at max speed (45 rad/s).
* **Micro-step quantisation** of the commanded rate per control tick, **deadband**, **command latency**.
* **Missed steps**: whenever the servo saturates on the stepper limit, the lost micro-steps are accumulated
  (`info["missed_steps"]`) — the encoders then disagree with open-loop step counting, as on hardware.
* Traction note: at θ = 31° with a 2.2 kg head the normal load per wheel is N = m g / (3 cos θ) ≈ 8.4 N, so
  with μ ≈ 0.9 the **transmissible torque is ≈ 0.22 N·m — about half the 0.41 N·m holding torque**.
  At 40°, N ≈ 9.4 N (+12 %). Grip, not motor torque, is usually the limiting factor.

### Sensors
* **IMU (Arduino Nano 33 IoT, LSM6DS3, no magnetometer)**: ZYX roll/pitch/yaw from the IMU site quaternion,
  gyro and accelerometer (specific force, +9.81 on z when level) in the head frame; white noise + bias
  random walk on every channel; yaw has its own (larger) drift because it is gyro-integrated.
* **Magnetic encoders**: absolute single-turn position (wrapped ±π) and velocity with noise.

### Ball imperfections
High-tessellation icosphere (`ball_mesh_subdivisions`, 642 vertices at level 3) with random ellipsoidal
stretch (non-sphericity) and Gaussian dents/bumps. MuJoCo collides meshes via their **convex hull**:
outward bumps act fully, inward dents become *flat spots* bridging the dent — which is precisely how a hard
dented shell rolls on flat ground. CoM offset is applied to the ball inertial frame.

### Fall / contact-loss detection
Tilt > threshold, **or** (virtual model) the ball-joint reaction force would have to *pull the head down*
(`cfrc_int` along head z < 0 for > 80 ms ⇒ the real head would lift off), **or** (roller model) no
roller–ball contact for > 80 ms.

---

## 5. Domain randomisation, terrain & disturbances

Every parameter below is a `DistributionParameter` editable in the GUI as **Constant**, **Uniform(min,max)**
or **Normal(μ,σ)** (with safety clamps) and is **re-sampled on every reset** — manual or automatic after a fall.

| Group | Parameters |
|---|---|
| Ball | sliding grip, torsional friction, rolling resistance, non-sphericity, dent depth (+count), CoM offset |
| Omniwheels | longitudinal grip, lateral roller resistance, rolling resistance, **per-wheel diameter offset** and **per-wheel grip offset** (asymmetric wear) |
| Head | CoG offset dx/dy/dz |
| Actuators | supply-voltage torque scale, deadband, latency (control ticks), servo stiffness, **control-loop timing jitter** (a tick sometimes takes one physics step more or less) |
| IMU/encoders | orientation noise & drift, yaw drift, gyro noise & bias walk, accel noise & bias walk, encoder velocity noise, **IMU mounting tilt** (constant attitude offset per episode), **stale samples** (the previous reading again, like an I²C hiccup) |
| Terrain | ground grip factor (per tile when *Variable grip* is on), **ground slope** (the whole floor incl. rough heightfield and obstacles tilts; the robot is spawned on the surface by ray cast) |
| Pushes | interval [s], magnitude [N], azimuth & elevation [deg], duration [s] — applied with `xfrc_applied` to head or ball |
| Episode | initial tilt, initial yaw, training target X/Y |

**Ball mass and head mass are constants** (Robot tab: *Ball mass*, default 0.955 kg; *Head mass (total)*, default
1.485 kg), not randomised. The head mass used to exist twice (a "geometry" value that built the model and a
randomised "total head mass" the simulator actually used), so changing the Robot-tab value had no effect on the
simulation. Now there is one value of each, used everywhere. *Parameter uncertainty* (below) can still shift
both by its ±%, like every other value you entered. Older project files are converted when opened (a constant
ball mass you had set is kept; the old 2–3 kg range is replaced by the default).

Parameters that change geometry (dents, non-sphericity, wheel diameters in roller mode) trigger an automatic
MJCF regeneration + recompile at reset (~0.1–0.2 s); everything else is patched in place (`mj_setConst`).
Ground friction is implemented with geom **priority** so that *ball surface × local ground grip* is what the
contact actually uses.

### Robustness schedule (when each randomisation switches on)

<img src="docs/img/app/robustness_schedule.png" alt="Robustness schedule in the Randomization tab" width="330" align="right">

*Randomization tab → Robustness schedule.* Instead of every randomisation following the curriculum difficulty
together, each group (IMU / encoders, actuators, ball, omniwheels, head, terrain, pushes) has a **Start** (the
difficulty where it begins), a **Full** (where it reaches its strength) and a **Strength** (the share of its
configured range used at full: a "% robustness" per group). Default: sensors first, then actuators, ball, wheels,
head, terrain and pushes last. *Ramp* follows the curriculum (the robot must succeed first) or the training steps
(5 % increments). A group at level 0 uses exactly its nominal values. The preview plot shows the ramps; during
training the *Training Progress* tab draws **Randomisation active [%]** per group over the steps (plus the
uncertainty), and the log / console report each group switching on and reaching full strength.

### Parameter uncertainty (±% on everything you set)

*Training tab → Parameter uncertainty* (also wizard step 5). On a chosen share of training episodes
every physical value is shifted by a random ±% (each value independently): ball / wheel / head sizes and masses,
zenith and wheel mounting angles, head CoM, motor data, and the centre of every randomization range above.
Timing, rewards and observations are not changed. It covers the fact that your measurements are never exact.

* **Change it while training runs** — it goes to all training environments at once and a pink marker shows on
  the plots — or set **Start after N steps** so the policy first learns the nominal robot.
* *Include sizes and angles* off = only masses, motor data and ranges (no model rebuilds).
* It makes the task harder, so training takes considerably longer: raise *total timesteps*. Typical use:
  ±3–5 % on 30–50 % of the episodes, switched on after the policy balances reliably.
* The viewport always shows your exact numbers; evaluation during training uses the uncertainty when it is on.
* **Automatic** (*Adjust automatically*, up to a maximum): after every evaluation the percentage goes up by 1 when
  the policy survives ≥ 90 % of the episode on the shifted robots, and down when it drops below 50 %.

**Map selector**: *Standard Flat Ground* or *Obstacle Arena* (walls + seeded boxes/cylinders).
**Layer checkboxes**: `Off (Ideal Nominal Physics)` collapses every distribution to its nominal value,
`Variable Ground Texture / Grip` (N×N friction tiles), `Procedural Rough Ground (Heightfield)` (multi-octave
noise re-generated every reset, flat spawn pad), `Walls / Arena Boundaries`, `Minor Ramps & Slopes`
(ridges of configurable slope), `Speed Bumps & Stairs`.

**Episode control**: auto-reset on fall, tilt threshold, contact-loss detection, spawn at exact centre (0, 0)
(to diagnose directional rolling bias), live waypoint `(X, Y)` changeable mid-episode via spinboxes or
Ctrl+click — also forwarded to all training environments while training.

---

## 6. Observation / action interface

This ordering is the contract between simulator, ONNX file, C++ export and Jetson runners
(`config_and_distributions.OBS_GROUPS`). Any group can be masked off in the GUI.

| # | Channel (C++ argument name) | Unit | Normalisation × |
|---|---|---|---|
| 0–2 | `imu_roll_rad`, `imu_pitch_rad`, `imu_yaw_rad` | rad | 1/0.3, 1/0.3, 1/π |
| 3–5 | `imu_gx_rads`, `imu_gy_rads`, `imu_gz_rads` | rad/s (head frame) | 1/2 |
| 6–8 | `imu_ax_ms2`, `imu_ay_ms2`, `imu_az_ms2` | m/s² (specific force) | 1/9.81 |
| 9–11 | `enc1_vel_rads` … `enc3_vel_rads` | rad/s | 1/20 |
| 12–14 | `enc1_pos_rad` … `enc3_pos_rad` (off by default) | rad, wrapped ±π | 1/π |
| 15–16 | `target_dx_m`, `target_dy_m` | m, heading (IMU-yaw) frame, clipped to 2 m | 1 |
| 17–19 | `prev_motor1_cmd` … `prev_motor3_cmd` | normalised [−1, 1] | 1 |

**Actions** (each maskable): 3 × normalised command in [−1, 1] →
*velocity mode* (default, matches step/dir or VACTUAL hardware): × `stepper_max_speed_rads` (45 rad/s) →
× steps/rad (200·µsteps/2π) = step rate; *torque mode*: × 0.41 N·m.

Frames: head x = forward (the "eye"), z = up. Wheel speed positive = right-handed about axle m<sub>i</sub>.

---

## 7. Training

The end goal is an RL policy; the suite gets there in three stages that run automatically when you press
**▶ Start** (*Training* tab):

1. **Classical teacher** (`classical_controller.py`). A cart-pole style controller on the ball:
   `a = k_tilt·θ + k_rate·θ̇ + k_vel·v + k_pos·x`, gains from **pole placement** (all four closed-loop poles at
   `−bandwidth`; note k_vel, k_pos > 0 — to come back the ball first rolls a little further away). It only uses
   what the real robot measures: IMU, encoder speeds (ball velocity via J⁻¹) and the target error. With the
   defaults it balances under full randomisation + random pushes for 60 s with zero falls in the simulator.
2. **Warm start** — behaviour cloning of the teacher into the tanh MLP: ~150 k demonstrations collected in
   parallel with executed-action noise (DART) for recovery states, then **2 DAgger rounds** (the student drives,
   the teacher labels every visited state), then the PPO critic is fitted to the demonstrations' returns.
   Takes ~1–2 min; the cloned network typically already balances 20/20 s at full randomisation.
   It is saved as `bc_policy.onnx`.
3. **PPO fine-tuning with an automatic curriculum** — training starts at *difficulty 0* (nominal physics, no
   pushes) and raises the difficulty by 0.25 whenever the mean survival of the last 40 episodes exceeds 85 %
   of the episode, up to 1.0 (full randomisation + pushes). The difficulty interpolates every randomised
   parameter between its nominal value and its random sample.

PPO fine-tuning after a warm start is deliberately **gentle** (learning rate × 0.3, clip range 0.1): with the
full learning rate PPO measurably destroyed the cloned behaviour (7/10 falls after 1 M steps).

**Best model selection** is done by **deterministic evaluation on fixed seeds** — 8 episodes of 40 s (twice
the training episode, to reward long-horizon robustness) every 100 k steps and right after the warm start:
fewest falls first, then survival, drift and tilt. The warm-started policy is the first "best"; when the
curriculum raises the difficulty the previous best is re-scored at the new difficulty, so an RL checkpoint
replaces it only if it is genuinely better. Noisy training returns are only used for the plots.

**Best on the exact and the shifted robots** (*Best model must also work on shifted robots*, on by default):
while parameter uncertainty is active, each evaluation also runs on robots shifted by it, and the **worse** of
the two scores decides; the log shows both.

**Observation memory** (*Network → Memory (readings)*, default 1 = off): the network gets the last k readings,
newest first (`imu_roll_rad`, …, `imu_roll_rad@t-1`, …). That lets it estimate things it cannot see in one
reading (e.g. which shifted robot it is on, latency). ONNX, C++ export (`kObsHistory`, a ring buffer inside;
call `bb8::reset_history()` when the controller restarts), the Jetson Python and C++ runners and the
implementation guide handle it. The warm-start teacher stays memoryless.

**Classical controller integral** (*Classical integral*, default 4): an integral term on the position error that
removes the steady drift on slopes and with a CoM offset (5° slope, 20 s: 3.4 m drift without, 0.2 m with). The
behaviour-cloning teacher keeps it off (a network without memory cannot copy an integrator).

Without a waypoint the target observation points back to the **spawn point** (on the robot: the odometry
origin), so holding position is observable for the network — without it the policies drifted metres away.

Controls: hidden layers (e.g. `64, 64`), init, observation/action masks, algorithm (PPO default, SAC),
parallel envs, timesteps, LR, rollout, batch, γ, auto-save every N steps / M minutes, warm start on/off,
teacher samples, curriculum on/off + threshold + step. **Start training, Stop training** (final checkpoint),
**Save / Open session**, **+ Add to queue / Queue…**. The status line shows steps/s, **ETA** and the curriculum
difficulty; curriculum steps are drawn as dashed lines in *Training Progress*.

```
workspace/
├ initial_policy.onnx/.json        cold start (architecture check)
├ bc_policy.onnx/.json             warm-start student (behaviour cloning)
├ best_policy.onnx/.json           best by deterministic evaluation (auto-exported)
├ checkpoints/ckpt_<tag>_<steps>.zip   auto / pause / manual / ram_ceiling / final
├ projects/                        project files (.bb8proj + a picture)
├ training_queue.json              the training queue
├ robot_logs/                      run logs fetched from the robot
└ sessions/session_<stamp>/        config.json, session.json, latest_model.zip, best_model.zip,
                                   best_policy.onnx/.json (this run's best), training_progress.csv, thumbnail.png
```

`training_progress.csv` logs per episode: timesteps, wall time, return, survival time, mean/max tilt, final
waypoint distance, fall flag, missed steps and curriculum difficulty.

Reward (weights editable live, plus plugin reward terms): alive + upright (1 − (tilt/limit)²) − angular
velocity − action − action rate − |ball velocity| − drift from spawn; with a target: − distance + progress +
reach bonus; − fall penalty. **Progressive shaping**: *Tilt progress* pays per degree the tilt gets smaller
(and charges per degree it grows; a potential difference, so wobbling earns nothing), *Stagnation* is a small
penalty for every step the tilt stays (|Δ| < 0.02°) at the same value outside a dead zone (default 2°: a robot
balancing under randomisation holds ~1–1.5° of lean, which must not be punished).

<br clear="right">

<img src="docs/img/app/lagrange_reward.png" alt="Reward function drop-down with the Lagrange settings" width="330" align="right">

**Lagrange reward** (*Episode tab → Reward function → Lagrange*): `reward = weight_V·V_n − weight_T·T_n −
weight_drift·drift` every control step, instead of the standard terms.
* `V_n`: potential energy of the head's centre of mass above the ball centre (joules), normalised: 1 = upright,
  0 = at the fall angle.
* `T_n`: kinetic energy of the whole robot (MuJoCo's energy, joules) divided by `m_head·g·l`, the energy of
  tipping the head over.
* `drift`: distance from the start point measured the way the robot itself can: ball velocity from the wheel
  encoders and gyro (`v = R·(ω_gyro − J⁻¹·ω_wheels)`), integrated in the start frame. In tests it stays within
  2 cm of the true position over 0.5 m of push-induced motion.
* *Robot reads its drift from the same odometry* (on by default): the "back to start" inputs (`target_dx/dy`
  without a waypoint) also come from that odometry instead of the simulator's true position, as on the robot.
* With a waypoint the standard target terms replace the drift term; the fall penalty always applies. The
  weights are adjustable live.

<br clear="right">

**Measured results** (simulator, 4-core CPU at ~1.4 k steps/s, full randomisation + random pushes,
evaluated on fresh seeds; default settings):

| Policy | 20 s episodes (10) | 60 s episodes (4) |
|---|---|---|
| Classical controller (teacher) | 0 falls · max tilt 3.2° · drift 0.08 m | 0 falls · 3.4° · 0.08 m |
| Warm-start student (BC + DAgger, ~1.5 min) | 0 falls · 3.2° · 0.08 m | 1 fall · 10.2° · 0.32 m |
| **After 600 k PPO steps** (curriculum reached difficulty 1.0 at 505 k, ~12 min) | **0 falls** · 3.9° · 0.29 m | **0 falls** · 4.8° · 0.34 m |
| Earlier pipeline: PPO from scratch, 1.2 M steps | mean survival ~7.5 s of 20 s | — |

RL fine-tuning improved long-horizon robustness over the cloned student (no falls in 60 s episodes) at the
cost of a little more drift. The classical controller is still the most robust policy in the simulator, so
use it for the first hardware tests and as the reference every RL policy has to beat.

---

## 7b. Training the stepper bench

<img src="docs/img/app/bench_training.png" alt="Bench tab: Train this bench with max speed, max acceleration and weakest motor" width="330" align="right">

Not only the robot can be trained: select **Stepper Bench** in the model switcher, open the *Bench* tab and
press **Train (PPO)** in *Train this bench*. The same training worker, plots, curriculum, best-model selection and
grid view are used; results go to `workspace/stepper_bench_rl/` and never overwrite the robot's policy.

* **Tasks**: *position* - turn the shaft to random target angles (±3 turns) and stop on them; *speed* - follow a
  jumping speed reference (0.1 s preview). The action changes the speed command by up to ±40 rad/s per 10 ms tick.
* **Why it needs learning**: the synchronous stepper model loses steps when the command changes faster than motor +
  load can follow (a jump from 0 to ~30 rad/s already stalls the omniwheel at low supply). A stall ends the
  episode. Load inertia ×0.7–6, supply, friction, latency and encoder noise are randomised, so the network learns
  an acceleration that works on a bench it cannot see.
* **Results** (8 random benches): naive control stalls 8/8 (position) and 5/8 (speed); a hand-tuned ramp controller
  has 0 stalls with score 67 / 95.5; PPO reaches 0 stalls and score ~74 (position, 400–600k steps, ~4 min on
  4 cores) and ~96 (speed, ~100k steps). Longer speed training can trade an occasional stall on the heaviest
  benches for accuracy; the app keeps the best *evaluated* network.
* **Test it**: *Simulate episode* (plots + 3D replay, green ball = target), *Compare all three* (network vs. ramp
  vs. naive on the same random benches) and **Run on the real bench** - the network runs on the PC and drives the
  Arduino closed loop at 100 Hz (`V <rad/s>` commands from the encoder samples; the encoder direction is checked
  first).
* **Stalls on the real bench** (e.g. right after the first target): the network was trained on a motor that
  follows up to 60 rad/s and ~2000 rad/s² changes; a weaker real setup (driver current, supply, wheel) loses steps.
  `sudo ./bench_policy_runner --mode test-limits` measures what yours follows and prints caps to use at once
  (`--max-speed`, `--max-accel`) and the values for *Max speed* / *Max acceleration* in *Train this bench* to
  retrain with. See [`deployment_jetson/bench_jetson/README.md`](deployment_jetson/bench_jetson/README.md) §4.
<br clear="right">

* **On the Jetson Nano** (no Arduino): **Export for the Jetson (C)…** writes the network as plain C
  (`bench_policy.c/.h`, checked against Python to 1e-6) plus `bench_policy_runner.c`, one program that drives
  the TMC2208 through JETGPIO (STEP 38 / DIR 40 / EN 7, microsteps set on MS1/MS2 36/37 to the trained value,
  step pulses from a real-time thread) and reads the AS5600 over I²C (pins 3/5) at 100 Hz, with encoder and motor
  test modes, stall / run-away / encoder-lost stops and a log the app can import. See
  [`deployment_jetson/bench_jetson/README.md`](deployment_jetson/bench_jetson/README.md).
* **Do it yourself**: *File → Export → Bench RL kit* (or the button in the tab) writes a zip with
  `stepper_bench.xml` (motor + omniwheel with a torque-limited speed actuator and angle/speed/torque sensors), the
  environment, `ppo_minimal.py` (PPO from scratch in ~150 lines of PyTorch), `train_sb3.py` and an XML-only env.
  The same files are in [`diy_ppo/`](diy_ppo/README.md). The plain XML has no step loss (MuJoCo motors cannot stall);
  the step-loss physics is in `stepper_bench.py` / `bench_rl_env.py`.

## 7c. Head only on a tilting board (physical test)

<img src="docs/img/app/head_board.png" alt="The head on the tilting board in the 3D view, with the Head test tab" width="760">

Before balancing on the ball, the head is tested on its own: it stands on its three omniwheels on a flat board
that people tilt by hand (*Flat surface design plan*, "head only, test 1"). Model **Head only on tilting board**
in the model switcher, settings in the **Head test** tab, results in `workspace/head_board_rl/`
(`head_board_env.py`, `head_board_panel.py`).

* **Two tasks** (from the plan's two requirement paragraphs, made so that a controller can make a difference):
  * **Go to the target and hold it** (default): the plan's "stay at the start position", with a target that
    starts 10–50 cm from the head (random direction, an orange disc on the board) and moves once per episode.
    With the target at the start (*Target distance* 0 / 0) braked wheels are already perfect and there is nothing
    to learn (see below); with a target, braked wheels stay 20–30 cm away. Inputs: the head's angular speed
    (gyro x/y/z), acceleration (x/y/z) and angle (roll/pitch/yaw) and the X/Y offset of the head from the target
    (`pos_dx_m`, `pos_dy_m`, start frame, from the wheel encoders). On the Jetson: `--target X Y` (m from the
    start; default the start).
  * **Drive uphill**: inputs IMU only. The board moves to a slope and **holds it for 6 s** (*Drive uphill: hold
    each slope*), so there is an uphill to find; when the head is far out, the next slope points back to the
    centre (as people tilting a board keep the head on it).
  * Outputs: three wheel speed commands, as the main model. Commands below the **deadband** (3 % of max) are 0, in
    training and on the Jetson: a network never outputs exactly 0, and 1 % of 12 rad/s is a 0.4 cm/s creep.
* **Is the position known?** Yes, from the wheel encoders. Each omniwheel spins about its axis *m*
  (see the C++ guide), so on a flat surface it drives **tangentially** at radius R·sin(zenith) ≈ 0.13 m from the
  head's axis: a standard three-wheel holonomic drive. (wheel speeds) · r = A · (vx, vy, ωz); the runner inverts A
  and integrates with the IMU yaw. In the simulator this odometry stays within 2 cm of the truth while the head
  drives. **Its blind spot:** when the wheels *slip* (the board too steep for their grip), the head slides while
  the encoders read zero - it does not know it moved. The 3D view shows both distances.
* **Board motion** as in the plan, except the tilt: **±15°** roll and pitch by default (the plan says ±30°, see the
  limits below; adjustable), a 2 × 2 m board, per axis a tilt speed ~ N(0, σ = 15)
  clipped to ±25, a new one every second and whenever an axis reaches its limit (then pointing back). The plan
  says rad/s; 15–25 rad/s would swing the board from −30° to +30° in about 0.04 s, so these are **°/s**
  (adjustable). **Training** starts gentle: the curriculum's first level is 30 % of the max tilt and tilt speed
  (±4.5° with the default ±15°; *Head test → Training → Start gentle*, adjustable or off) and grows to the full
  tilt as the head survives most episodes. So during the first training minutes the agents' board only tilts
  a few degrees; the 3D view always uses the *Board level* of its own (default 1 = full tilt).
* **Physical limits of this head** (shown live in the tab): the wheels push only tangentially, so holding against
  a slope needs tan α ≤ μ/2 - about **24°** with grip μ = 0.9; the centre of mass (≈ 12 cm above the wheel
  contacts with the default values) leaves the support triangle at about **28°**. The plan's ±30° on both axes is
  a slope of up to 39°: no controller can keep the head in place there. With ±20° both axes at their limit are a
  27° slope, still past the grip limit: then 4–5 of 6 runs end in a slide whatever the controller (measured with
  *Compare controllers*), which hides any difference between controllers. Hence the default **±15°** (21° at
  most, under the grip limit); the tab flags settings past the limit. In the simulator
  held wheels keep the head within 1 cm on 15° (2 s), it starts sliding around 20–24°.
* **Wheel model**: the steppers follow their command (with *Max wheel acceleration*); each wheel's traction is
  solved so it does not slip, capped at grip × its normal force; the rollers slide freely sideways.
* **Wheel speed scale**: an action of 1 is *Max wheel speed* of this tab (12 rad/s ≈ 0.35 m/s at the rim), not the
  robot's 45 rad/s: on the robot's scale PPO's exploration alone drove the head at ~0.5 m/s and off the board.
  The exported network carries the scale and the Jetson runner uses it.
* **Rewards** (both computed every step, see the reward CSV):
  * *target* (d = distance to the target): `w·e^(−d/0.1 m)` (closeness first) + progress towards the target (per
    m) − a slight overshoot penalty (moving away from the target while within 5 cm) − within 5 cm `2 · mean
    |command|` (hold still, no creep) − `0.2·(e^(d/0.25 m) − 1)` (exponential with distance).
  * *climb*: `20 · (height gained by driving, m/s)` - negative when going down; halved below 0.05 m/s;
    − `0.05·(e^(0.5·Δv/0.01 m/s) − 1)` above 0.15 m/s, **capped at the fall penalty per step** (uncapped it
    reached −10⁸ in one step when the head slid at 0.6 m/s).
  * both: −50 and the episode ends when the head tips over (> 45° to the board) or leaves the board.
* **What to expect from training**: the network has to learn to drive to the target on a tilting board and stop
  there (braked wheels: ~70, hand-written controller: ~92 at full tilt). Watch it in the 3D view: **▶ Simulate it** on the model
  card (or *Head test → 3D view driven by → Trained network*).
* **3D view and verification** (Head test tab): *3D view driven by*: the trained network of this project, the
  **untrained network** (exactly what training starts from: same inputs, 0 steps), any network file (e.g. a
  shorter training), the hand-written controller, **motors on, wheels held still**, or **no controller** (motors
  off, wheels spin freely - the head rolls downhill). *Board level* 0–1 sets the tilt (0 = the curriculum's first
  level); *Same board motion every episode* replays one board motion (seed) so controllers can be compared by eye.
  **Compare controllers…** runs all of them (+ every trained network of this project, oldest training first) on
  the same board motions and shows survival, falls, distance, climb speed, head tilt, the board angle reached and
  the training score side by side (save as .csv).

  <img src="docs/img/app/head_compare.png" alt="Compare controllers: no controller, held wheels, hand-written, untrained and trained networks on the same board motions" width="760">

  Measured (*go to the target*, full tilt ±15°, 8 episodes each, the same board motions; the screenshot above):

  | Controller | Mean distance to target | Falls | Score |
  |---|---|---|---|
  | No controller (motors off) | 53.5 cm | 8 of 8 | −72.1 |
  | Motors on, wheels held | 35.1 cm | 0 | 64.9 |
  | Untrained network (0 steps) | 35.1 cm | 0 | 64.9 |
  | Hand-written controller | 16.9 cm | 1 | 75.3 |
  | Imitation only (warm start, before PPO) | 17.1 cm | 1 | 75.1 |
  | **Trained, 600 k steps** | **15.1 cm** | 1 | **76.8** |

  The untrained network scores exactly like held wheels: its outputs start tiny and the deadband makes them 0.
  Most of what training gains comes from the warm start (it copies the hand-written controller); 600 k PPO steps
  add a little on top (15.1 vs 17.1 cm). **PPO from random weights did not learn this task** in 1 million steps
  (it stayed as far from the target as held wheels): its exploration throws the head around the board - hence the
  warm start (*Head test → Training → First imitate the hand-written controller*, on by default).

  With the old task (*stay at the start*, target 0 / 0) and ±20° no controller could do better than braked wheels:
  standing still is already right until the wheels slip, and past the grip limit nothing helps. That is why the
  target and the ±15° default were introduced.
* **Contacts**: the wheel pads are stiff contacts on a 6 cm board (they stay within 0.5 mm of the surface) and the
  episode ends as soon as a wheel leaves the board, before the head can swing over the edge and under the board.
* **Training plots** for this model: *Head tilt on the board* is how much the head rocks on its wheels (episode
  mean), not the board angle; *Distance from the target* at the episode end. The first point appears when
  the first 20 s episode ends.
* **On the Jetson**: export the network (**Export…** on the model card, or *File → Export → Best policy (.onnx)*
  with this model selected - both take this project's trained head network), copy
  it to the robot and run `python3 jetson_control_loop.py --policy head_policy.onnx` - the runner sees in the
  network that it was trained for the head task and uses the head loop (inputs by name, the same odometry, the
  same acceleration limit, a 40° tip-over stop); `--head-board` forces it. Python runner only.

## 8. Export suite

| Button | Output |
|---|---|
| **Best policy (.onnx)** | copy of `best_policy.onnx` (asks the worker to snapshot the current policy first). Inputs `obs_raw [batch, n]` in **physical units** (normalisation & clipping are inside the graph); outputs `action [batch, 3]` ∈ [−1, 1] and `motor_cmd_rads` (or `motor_cmd_torque_nm`). Metadata: `obs_names`, `obs_scale`, `action_names`, `action_mode`, `layer_sizes`… Opset 17 / IR 8 for older JetPack ONNX Runtime builds. |
| **C++ policy (.cpp/.h)…** | `bb8_policy_inference.cpp/.h`: C++11 + `<cmath>` only, weights as `static const float`, no heap. API: `bb8::compute_commands(const SensorInput&)` → `MotorOutput` (recommended), `bb8::compute_stepper_commands(float imu_roll_rad, …, float* out_motor1_step_rate, …)` (positional, used by the Jetson runner; returns `false` on NaN/Inf), `bb8::policy_forward_safe()`, `bb8::policy_selftest()` and `extern "C" bb8_policy_forward_c()` (for ctypes). Option **Include an implementation guide** (on by default) adds `IMPLEMENTATION_GUIDE.md` (how to call it from your own code; every input with unit, frame, sign and where it comes from; the outputs; timing; safety; common mistakes), `example_main.cpp` (a complete fixed-rate control loop with four hardware functions to fill in; compiles as is) and `io_diagram.svg`. The same guide opens in the app, and *Help → Using the C++ policy in your own code* shows it for the current policy without exporting. |
| **Telemetry (.csv)** | timeline buffer (all channels) + training curves (+ the session's `training_progress.csv`). |
| **Reward functions over time (.csv)** | every reward function, not only the one being trained with, from the 3D view's timeline: `t`, `episode`, `reward_used`, `reward_<function>` per step, `return_<function>` (running sum per episode), and every term (`standard.upright`, `lagrange.lagrange_V`, `hold.close`, `climb.too_fast`, …). Robot: *standard* and *Lagrange*; head on a board: *hold* and *climb*. If a training run exists, its per-episode returns are copied next to it (`…_per_episode.csv`): `training_progress.csv` now has a `return_<function>` column for every reward function. |
| **Experiment bundle (.zip)** | `bb8_experiment_<timestamp>.zip`: policy (.onnx + .json), C++ (.cpp/.h + implementation guide), telemetry CSVs, the exact MuJoCo `.xml`, `config_snapshot.json` (every randomisation & hyper-parameter), manifest. |
| **Bench RL kit (.zip)** | `stepper_bench.xml`, `validation_rig.xml`, `bb8_robot.xml`, the stepper-bench RL environment and PPO scripts for training your own controller outside the app ([`diy_ppo/`](diy_ppo/README.md)) |
| **Jetson package (.zip)** | everything the robot needs, ready to `scp`: runners, Arduino sketch, CMake, the RL policy (ONNX + C++ + implementation guide), the classical controller (Python + C++ with the *same* API), `DEPLOY.md` with the exact commands, and a **`robot_hw_config.json` generated from the simulator config** (geometry, rates, limits) — wiring fields of the template (I²C, UART, GPIO, signs, currents) are preserved, so geometry can no longer get out of sync by hand-copying. |
| **Episode video (.mp4/.gif)** | renders the recorded timeline at 1280×720 / 30 fps with the current camera and trail overlay. |

The ONNX graph and the C++ code are verified against the numpy reference forward pass in the tests
(max error < 1e-5).

---

## 9. Jetson Nano deployment guide

### 9.1 Hardware architecture

```
                 ┌──────────────────────────── HEAD ────────────────────────────┐
                 │                                                              │
 ┌───────────────┴──────┐  I2C slave 0x42 (2nd bus SERCOM1: D11=SDA, D13=SCL)   │
 │ Arduino Nano 33 IoT  │◄──────────────┐                                       │
 │ LSM6DS3 6-DoF IMU    │               │  /dev/i2c-1 (pins 3 SDA, 5 SCL, 3.3 V) │
 │ Mahony AHRS @416 Hz  │               │                                       │
 └──────────────────────┘     ┌─────────┴──────────┐   I2C 0x70   ┌──────────┐  │
                              │   NVIDIA Jetson    ├─────────────►│ 3 I2C    │  │
                              │       Nano         │ one bus each │ buses or │  │
                              │ policy @100 Hz     │ (0x36 fixed) │ SPI ADC  │  │
                              │ (ONNX RT / C++)    │ or SPI ADC   └┬───┬───┬─┘  │
                              └──┬───────────┬─────┘               ▼   ▼   ▼     │
                       USB/UART  │           │ GPIO (alt.)     AS5600 ×3 magnetic│
                     (VACTUAL)   ▼           ▼ STEP/DIR/EN     encoders on the   │
                 ┌──────────┬──────────┬──────────┐            rear motor shafts │
                 │ TMC2208 1│ TMC2208 2│ TMC2208 3│  VM 12–24 V (3S/4S LiPo)      │
                 └────┬─────┴────┬─────┴────┬─────┘                              │
                      ▼          ▼          ▼                                    │
               JK42HS40-1704 ×3 (0.41 N·m, 1.7 A) + 58 mm omniwheels @ 0/120/240°│
                 └──────────────────────────────┬───────────────────────────────┘
                                                ▼  zenith contact angle 31° → 40°
                                         hand-coated epoxy/sawdust ball
```

### 9.2 Wiring tables

**Arduino Nano 33 IoT ↔ Jetson** (3.3 V logic on both sides — the Nano 33 IoT is *not* 5 V tolerant)

| Nano 33 IoT | Jetson 40-pin header | Note |
|---|---|---|
| D11 (SDA, SERCOM1 PAD0) | pin 3 (I2C1_SDA, `/dev/i2c-1`) | carrier has 2.2 kΩ pull-ups |
| D13 (SCL, SERCOM1 PAD1) | pin 5 (I2C1_SCL) | |
| GND | pin 6 | common ground |
| VIN | pin 2 or 4 (5 V) | or USB from the Jetson |

The LSM6DS3 sits on the Nano's *main* I2C bus where the SAMD21 must be master, so the Jetson link uses the
second hardware I2C (SERCOM1) on D11/D13 where the SAMD21 is a slave.

**AS5600 encoders** — two ways (`encoder_interface` in `robot_hw_config.json`, and *Robot tab → Wheel encoders*
in the app so the simulator trains with the same resolution):

* **I²C** (`"i2c"`): every AS5600 has the same fixed address 0x36, so without a multiplexer each encoder needs
  **its own I²C bus**: `"encoder_i2c_buses": [a, b, c]` (wheel 1, 2, 3; three different buses). The IMU (0x42)
  may share one of them. `"encoder_mux_addr"` is only for an optional TCA9548A (`null` = none).
* **Analog** (`"analog"`): the AS5600 OUT pin (0–3.3 V = 0–360°) into an **MCP3208** (12 bit) or **MCP3008**
  (10 bit) SPI ADC — the Jetson has no analog inputs. Uses no I²C bus at all.

| MCP3208 / MCP3008 | Connects to |
|---|---|
| VDD, VREF | Jetson 3.3 V (same supply as the AS5600s: ratiometric reading) |
| AGND, DGND | GND |
| CLK / DOUT / DIN / CS | Jetson pins 23 / 21 / 19 / 24 (SPI1, enable with `jetson-io`) |
| CH0 / CH1 / CH2 | AS5600 OUT of wheel 1 / 2 / 3 (`"encoder_adc_channels"`) |

  Each angle is the median of 3 conversions (a sample caught at the 360° → 0° jump is dropped). With a 10-bit
  ADC the angle step is 4× coarser (0.35°), so the wheel-speed estimate is noisier: select the same ADC in the app
  before training. Python runner: `pip3 install spidev`.

AS5600: VCC 3.3 V, DIR → GND, diametric 6 × 2.5 mm magnet glued centred on the rear shaft, 0.5–3 mm gap.

**TMC2208 (recommended: UART VACTUAL velocity mode)** — the driver's internal step generator makes the
pulses, so Linux scheduling jitter cannot cause missed steps. TMC2208 has a fixed UART address, so each driver
gets its own UART: e.g. an FT4232H quad USB-UART (`/dev/ttyUSB0..2`) or three CP2102 adapters.

| TMC2208 pin | Connection |
|---|---|
| VM / GND | motor supply 12–24 V, 100 µF low-ESR cap at each driver |
| VIO | 3.3 V |
| EN | GND (always enabled) — or a Jetson GPIO for a hardware kill |
| MS1 / MS2 | GND (ignored once UART sets MRES) |
| PDN_UART | USB-UART **RX** directly, **TX through 1 kΩ** (single-wire half duplex). Some StepStick boards need the PDN/UART solder bridge closed. |
| A1 A2 B1 B2 | motor coils |

Run-current: `tmc_irun` (default 20/31 ≈ 1.15 A RMS with 0.11 Ω sense resistors), hold `tmc_ihold`;
spreadCycle is enabled for torque at speed.

**Alternative STEP/DIR mode** (`-DUSE_STEP_DIR=ON`, libgpiod, 20 kHz SCHED_FIFO DDS thread, max 10 k µsteps/s per
motor → 8 µsteps gives ≈39 rad/s, use 4 µsteps for the full 45 rad/s):

| Signal | Motor 1 | Motor 2 | Motor 3 |
|---|---|---|---|
| STEP | pin 29 (gpio149) | pin 33 (gpio38) | pin 37 (gpio12) |
| DIR | pin 31 (gpio200) | pin 35 (gpio76) | pin 38 (gpio77) |
| EN (shared, active low) | pin 40 (gpio78) | | |

(Line numbers are `gpiochip0` offsets on JetPack 4.x; verify with `gpioinfo`. Set them in `robot_hw_config.json`.)

**Power**: Jetson from a dedicated 5 V/4 A barrel supply (jumper J48) or a 5 V/5 A BEC; motors from the LiPo;
*all grounds common*. Add an inline fuse and a physical kill switch on VM.

### 9.3 Flash the Arduino

1. Arduino IDE → Boards Manager → *Arduino SAMD Boards* → board **Nano 33 IoT**.
2. Library Manager → **Arduino_LSM6DS3**.
3. Open `deployment_jetson/arduino_nano33iot_imu_i2c/arduino_nano33iot_imu_i2c.ino`; adjust `kAxisMap`/`kAxisSign`
   so that the head frame is **x forward (eye), y left, z up**; upload.
4. Serial monitor (115200) prints roll/pitch/yaw in degrees; the LED is on during gyro calibration.

The 24-byte I2C packet, commands (0x01 re-calibrate, 0x02 zero yaw, 0x03 Mahony gains) and scaling are
documented at the top of the sketch.

### 9.3b The easy way: export a Jetson package

*File → Export → Jetson deployment package* (or the button in the *Training* tab) writes
`bb8_jetson_package_<time>.zip`. Unzip it on the Jetson and follow its `DEPLOY.md`:

```bash
python3 jetson_control_loop.py --test signs
```

```bash
sudo chrt -f 80 python3 jetson_control_loop.py --controller classical
```

```bash
sudo chrt -f 80 python3 jetson_control_loop.py --policy policy/best_policy.onnx
```

`--controller classical` runs the classical balance controller (first closed-loop test / fallback). The C++
runner builds against either `policy/cpp` (RL) or `classical/cpp` (classical) — same API.
`--test <name>` runs the hardware side of the [verification examples](#10-real-world-verification-examples):
`signs`, `imu-noise`, `encoder-turns`, `motor-step`, `ratio`, `spin`, `straight`, `fall-time`. Each writes
`verification_results/<test>_<time>.json`, which the desktop app imports and compares with the simulator.

### 9.4 Prepare the Jetson Nano (JetPack 4.6.x)

```bash
sudo apt-get update
```

```bash
sudo apt-get install -y python3-pip i2c-tools cmake g++ libgpiod-dev
```

```bash
sudo usermod -aG i2c,dialout,gpio $USER
```

```bash
pip3 install numpy smbus2 pyserial onnx
```

Install ONNX Runtime for JetPack (GPU build from the NVIDIA Jetson Zoo matching your JetPack/Python; the
CPU-only `onnxruntime` wheel also works — a 64×64 MLP runs far below 1 ms on the Cortex-A57).

Check the bus — you should see `0x42` (Arduino) and `0x70` (mux):

```bash
i2cdetect -y -r 1
```

Copy to the Jetson: the `deployment_jetson/` folder, the exported `best_policy.onnx` and/or `bb8_policy_inference.cpp/.h`
(both are inside the experiment bundle). Edit `robot_hw_config.json`: **geometry must match the simulation the
policy was trained with** (ball radius, wheel radius, zenith angle, azimuths, max wheel speed, microsteps).

### 9.5 Python runner (ONNX Runtime)

```bash
cd deployment_jetson
```

```bash
python3 jetson_control_loop.py --dry-run --policy best_policy.onnx
```

```bash
sudo chrt -f 80 python3 jetson_control_loop.py --policy best_policy.onnx
```

`--target X Y` enables waypoint driving (odometry from encoders + gyro via J⁻¹), `--cpp-lib build/libbb8_policy.so
--policy-meta best_policy.json` uses the exported C++ through ctypes instead of ONNX Runtime. Every cycle is
logged to `jetson_run_log.csv` (same channel names as the simulator telemetry → compare sim vs. real in any
plotting tool).

### 9.6 C++ runner (hard real-time)

```bash
cd deployment_jetson && mkdir -p build && cd build
```

```bash
cmake .. -DPOLICY_DIR=/home/jetson/bb8_export/cpp
```

```bash
make -j4
```

```bash
sudo ./bb8_jetson_runner ../robot_hw_config.json
```

Variants: `-DUSE_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=/usr/local` (runs `policy_onnx` from the config instead of the
compiled weights), `-DUSE_STEP_DIR=ON` (GPIO pulses via libgpiod). The runner uses `mlockall`, `SCHED_FIFO` and
absolute-time `clock_nanosleep`, reports loop time and overruns, and also builds `libbb8_policy.so` for Python.
The generated `compute_stepper_commands` (RL and classical) returns `false` on a NaN/Inf input or output; the
runner then stops the motors, as it does for a tilt above the cut-off or an IMU timeout.

### 9.7 Software-in-the-loop check (on the PC, before touching hardware)

```bash
python3 deployment_jetson/jetson_control_loop.py --sil --policy workspace/best_policy.onnx --seconds 20
```

`--sil` replaces the hardware drivers with the MuJoCo environment but keeps **everything else identical**
(absolute encoder wrapping + differentiation + low-pass, odometry, target transform, observation assembly,
policy call, command scaling), printing odometry next to ground truth. Add `--sim-config config_snapshot.json`
from a bundle to reproduce the exact trained configuration.

### 9.8 Bring-up checklist

1. Robot on a stand, ball removed. `--dry-run`: tilt the head forward → `imu_pitch_rad` must become **positive**
   (nose-down = +pitch about +y); roll right → `imu_roll_rad` positive; rotate CCW (from above) → `imu_gz_rads` positive.
2. Spin each wheel by hand in its positive direction (right-handed about the axle that points inward/up) →
   `encN_vel_rads` positive; otherwise flip `encoder_direction_sign`.
3. Command a small positive speed per motor (e.g. temporarily via the Python REPL with `TMC2208UART.set_velocity`)
   → encoder must read positive; otherwise flip `motor_direction_sign`.
4. Verify the zenith angle you built matches `zenith_angle_deg` (the policy is geometry-specific — retrain
   when moving from 31° to 40°).
5. First balance attempts with a tether and the `tilt_cutoff_deg` safety stop (default 35°); keep a hand on the VM kill switch.

---

## 9b. Stepper bench: one motor + encoder

**Helpers in the Bench tab:** **Auto-detect** finds the Arduino running the bench sketch and connects;
**Upload sketch…** compiles and uploads `arduino_stepper_bench.ino` with `arduino-cli` (found next to the app, in an
installed Arduino IDE 2, on PATH, or downloaded once from downloads.arduino.cc after you agree); the board is
identified automatically (pick it from a list for clones); **Wiring diagram…** shows the connections. The same
upload works from the command line: `python arduino_tools.py upload [PORT] [FQBN]`.

The smallest real-hardware check: one stepper with the encoder on the rear shaft and (optionally) the omniwheel
on the output shaft, clamped so it spins freely. Model switcher → **Stepper Bench (motor + encoder)**, tab
**Stepper Bench**.

The **3D view orientation** group sets how the model sits on the desk so it looks like your setup: lying on a
printed L-bracket, standing on its back (encoder standoffs down, shaft up) or free, plus Rotate X / Y / Z for any
other angle (the model is put back on the desk automatically). This only changes the picture: the rotor is
balanced, so gravity does not affect the motor simulation.

**Wiring** (Arduino Uno / Nano, or the Nano 33 IoT with VIO = 3.3 V) — see the header of
`deployment_jetson/arduino_stepper_bench/arduino_stepper_bench.ino`:

| TMC2208 | Arduino | | AS5600 | Arduino |
|---|---|---|---|---|
| STEP | D2 | | VCC | 5 V (or 3.3 V, check the board) |
| DIR | D3 | | GND | GND |
| EN | D4 (LOW = on) | | SDA | A4 |
| MS1 / MS2 | D5 / D6 (set by the sketch) | | SCL | A5 |
| VIO / GND | 5 V (3.3 V on Nano 33 IoT) / GND | | DIR | GND |
| VM / GND | 12–24 V motor supply, common GND | | | |

**Workflow**
1. Set the load (bare shaft / 58 mm omniwheel with its mass / disc) and the microsteps.
2. Pick a profile — `step` (latency, overshoot), `staircase` (speed ratio at 5 speeds), `ramp` (stall speed),
   `sine` (dynamic tracking), `move` (exactly N revolutions: count them!) — and press **Simulate**.
3. Choose the serial port, **Connect**, **Run profile on hardware**. The plot shows command, simulation and
   hardware live, and the 3D shaft follows the *real* encoder. The run is saved to `workspace/telemetry/`.
4. The table compares simulation and hardware: speed ratio, latency, tracking error, rotor lag, final position
   error, turns, encoder noise, lost synchronism — with PASS / CHECK and a plain-language summary (wrong
   microsteps, mirrored encoder, lost steps, extra latency). **Apply identified parameters** writes the measured
   latency, encoder noise and usable max speed into the simulator (bench *and* robot randomisation).
5. Manual speed slider + Stop for free experiments. ESC stops the bench motor too.

The bench simulation uses the **synchronous stepper model** (torque = T(ω)·sin(50·lag), detent torque,
damping relative to the rotating field, friction), so it reproduces missed steps, pull-in limits and stalls
like a real stepper — this is also how you find out how good the robot simulator's simpler velocity-servo
stepper model is. Without hardware: `python tools/fake_bench_arduino.py --latency 0.03 --real-microsteps 8`
prints a virtual port to connect to. On the robot, `jetson_control_loop.py --test bench --motor 1
--profile staircase --test-speed 20` runs the same profiles on a wheel and writes a CSV for *Import real log*.

---

### Bench runner command line (`bench_policy_runner` on the Jetson)

`bench_policy_runner` is the program from *Bench tab → Export for the Jetson (C)…*
([`deployment_jetson/bench_jetson/`](deployment_jetson/bench_jetson/README.md)). It runs the trained network (or
the hand-written ramp controller) on the real motor at the network's control rate (100 Hz): AS5600 angle →
position and speed → network → speed command → step pulses (own real-time thread) → TMC2208. Build it with
`make`; run it with `sudo` (JETGPIO needs it). `--help` prints the options and which network is built in.

```bash
sudo ./bench_policy_runner [options]
```

**Modes**

| `--mode` | What it does | Motor |
|---|---|---|
| `run` *(default)* | The network (or `--controller ramp`) drives the shaft to targets (position task) or follows speeds (speed task) for `--seconds`, printing goal and shaft once a second and the RMS error at the end. | on |
| `test-encoder` | Prints angle, turns, speed and magnet status 10× a second for `--seconds`: turn the shaft by hand and check they follow. | **off** |
| `test-motor` | Turns +5, −5, +15, −15 rad/s for 1 s each and prints the ratio of encoder turns to commanded turns: about **1.00** each. ~2 or ~0.5 = microsteps differ (MS1/MS2 wiring). | on |
| `test-limits` | Ramps to 10…60 rad/s with 250…4000 rad/s² in both directions, compares the step pulses sent with the turns the encoder saw, and prints the fastest speed / acceleration that work, safe values (80 % / 60 %), the `--max-speed` / `--max-accel` to use now and the *Max speed* / *Max acceleration* to retrain with. About a minute. | on |

Every mode except `test-encoder` first turns the motor at 3 rad/s for 0.4 s to learn which way the encoder counts.

**Options**

| Option | Default | Meaning |
|---|---|---|
| `--mode M` | `run` | `run`, `test-encoder`, `test-motor` or `test-limits` (above). |
| `--controller C` | `policy` | `policy` = the trained network; `ramp` = the hand-written controller (300 rad/s², ≤ 40 rad/s), to compare with. |
| `--seconds S` | `30` | Run time of `run` and `test-encoder`. |
| `--targets a,b,…` | random | Fixed goals, used in turn and repeated: **turns** (position task, from where the shaft was at the start) or **rad/s** (speed task). Without it: random like in training (±3 turns; speed task ±55 rad/s, 20 % zero). |
| `--hold S` | random | Seconds per goal. Without it: random between the training values (1.5–3 s). |
| `--seed N` | `1` | Seed of the random goals (same seed = same sequence). |
| `--log FILE` | none | CSV log, one row per tick: `t_s, cmd_rads, step_hz, enc_raw, magnet, goal, enc_pos_rad, enc_vel_rads`. Import it in the app: *Stepper Bench → Import real log*. |
| `--max-speed R` | no cap | Caps the command at ±R rad/s. |
| `--max-accel A` | no cap | Caps how fast the command may change, A rad/s². The network sees the capped command as its previous command. Use the values `test-limits` prints; better: retrain with them. |
| `--encoder E` | `i2c` | `i2c` = AS5600 registers on `--i2c-bus`; `analog` = the AS5600 OUT pin through an SPI ADC (the Jetson has no analog inputs; uses no I²C bus). |
| `--i2c-bus N` | `1` | I²C bus of the AS5600 (`1` = header pins 3 SDA / 5 SCL). |
| `--spi-dev DEV` | `/dev/spidev0.0` | SPI device of the ADC (`analog`). Enable SPI1 with `jetson-io` (pins 19/21/23/24). |
| `--adc CHIP` | `mcp3208` | `mcp3208` (12 bit) or `mcp3008` (10 bit). |
| `--adc-ch N` | `0` | ADC channel the AS5600 OUT pin is wired to. |
| `--step P` `--dir P` `--en P` | `38` `40` `7` | TMC2208 STEP / DIR / EN pins (board numbering, = `TMC2208_Driver.h`). EN is active low. |
| `--ms1 P` `--ms2 P` | `36` `37` | TMC2208 microstep pins; set automatically to the microsteps the network was trained with (2/4/8/16). |
| `--as5600-dir P` | `35` | Pin holding the AS5600 DIR input low (fixed counting direction); `-1` = not connected. |
| `--help` | | Options, plus the task and microsteps of the built-in network. |

**Safety stops** (the motor stops and the driver is switched off, EN high): Ctrl-C; a stall (the command is above
3 rad/s but the shaft turns at less than a quarter of it in that direction for 0.3 s); a run-away (position task,
more than 10 turns from the goal); the encoder not answering more than 5 times in a row.

**Exit code**: `0` = finished (or Ctrl-C), `1` = stopped by a safety check, or a start-up problem (no encoder,
motor not turning, JETGPIO not available).

**Examples**

```bash
sudo ./bench_policy_runner --mode test-encoder --seconds 10
```

```bash
sudo ./bench_policy_runner --mode test-limits
```

```bash
sudo ./bench_policy_runner --targets 1,-1,0.5 --hold 3 --seconds 60 --log run.csv
```

```bash
sudo ./bench_policy_runner --controller ramp --log ramp.csv
```

```bash
sudo ./bench_policy_runner --max-speed 30 --max-accel 800
```

```bash
sudo ./bench_policy_runner --encoder analog --adc mcp3208 --adc-ch 0
```

## 9c. Controlling the robot from the app

The Jetson package contains **`jetson_agent.py`** (standard library only, Python 3.6+). On the Jetson:

```bash
cd bb8_jetson && python3 jetson_agent.py
```

It prints the robot's IP address and the **access key** (`agent_token.txt`; exporting the package from the app
fills the key in on the PC automatically). In the app, tab **Robot (Jetson)**: enter the address → *Connect*.

* **Send trained policy** (workspace `best_policy.onnx` → `policy/best_policy.onnx`) and **Send geometry settings**
  (ball, wheels, zenith, rates, limits → `robot_hw_config.json`; wiring fields untouched, backup `.bak`). The status
  line warns when the robot's geometry differs from the simulator.
* **Run**: balance with the classical controller or the RL policy, or any bring-up test, for a set time. Prompts of
  the interactive tests ("tilt the head nose-down…") appear in a yellow box with a *Done - continue* button.
* **Live data**: tilt and wheel speeds (command vs. encoder) in the tab; the robot is also mirrored in the 3D
  view and the main telemetry plots (simulation paused, overlay "REAL ROBOT"). Test results come back
  automatically and are saved to `workspace/robot_results/`; *Get last run log* downloads the CSV log.
* **E-STOP** (red button, or **Esc** anywhere): stops the run and commands zero speed on every TMC2208.
  If the PC disconnects during a run, the agent stops the robot after 2 s (unless *Keep running* is ticked).
* **Simulated robot on this PC** starts the same agent locally with the MuJoCo model instead of hardware, so the
  whole workflow can be tried before the robot exists.
* Start at boot: `sudo cp bb8-agent.service /etc/systemd/system/ && sudo systemctl enable --now bb8-agent`
  (edit user / folder in the file first).

## 9d. Hardware bring-up wizard

*Tools → Hardware bring-up wizard* (Ctrl+B) walks through 18 steps: wire and test one motor on the bench →
measure the robot → wire the head → connect → encoder count → sign check → IMU noise → motor step → spin →
straight line → fall time → first balance with the classical controller → (push recovery) → first balance with
the RL policy. Each step explains what to do (wiring diagrams included), runs the test on the robot or reads the
bench result with one click, compares with the simulator's prediction and stores **PASS / CHECK** in
`workspace/bringup_progress.json`, so you can stop and continue later. *Apply* writes measured values (masses,
IMU noise, latency…) back into the simulator. Optional steps can be skipped.

---

## 10. Real-world verification examples

*Tools → Real-world verification examples* (or `python verification_examples.py list`, printable
[`VERIFICATION.md`](VERIFICATION.md)) — thirteen short experiments, in the order you should do them:

| # | Experiment | Time | What it verifies / identifies |
|---|---|---|---|
| 1 | Measure & enter your robot | 10 min | ball Ø & mass, head mass & CoG (pencil balance), wheel Ø, zenith → **Apply** to config |
| 2 | **Bare stepper + encoder bench** ([9b](#9b-stepper-bench-one-motor--encoder)) | 10 min | microsteps, direction, latency, missed steps, stall speed of one motor |
| 3 | Encoder count (turn wheels by hand) | 2 min | encoders, mux channels, signs |
| 4 | Wiring & sign check (interactive) | 3 min | IMU axes, gyro sign, encoder directions vs. simulator conventions |
| 5 | IMU noise & drift (robot still) | 2 min | sensor noise → **Apply** to IMU randomisation |
| 6 | Ball roll-out from a 2 cm ramp (no electronics) | 5 min | **identifies the rolling resistance** of your ball on your floor |
| 7 | Wheel → ball transmission ratio (rig) | 5 min | wheel Ø, microsteps, roller slip |
| 8 | Motor step response | 3 min | latency, speed ratio, missed steps |
| 9 | Spin in place (head held) | 2 min | Jacobian: zenith angle, wheel radius, motor order & signs |
| 10 | Drive straight (head held) | 3 min | "forward" convention, odometry |
| 11 | Passive fall time (motors holding) | 5 min | masses / inertia / holding torque (open-loop dynamics) |
| 12 | First balance with the classical controller | 5 min | closed loop: max tilt & drift vs. simulator |
| 13 | Push recovery (10 N, 0.2 s) | 5 min | disturbance rejection vs. simulator |

For each: procedure + equipment + safety note, **Compute simulator prediction** (from your current
config), type your measurement or **Import runner result (.json)**, **Compare** (PASS / CHECK with the
error), and where meaningful **Apply** (writes the measurement or the identified parameter into the config).

---

### Sensitivity report (*Tools → Sensitivity report*)
Changes one value at a time by −x % and +x % (ball radius / mass / inertia, head mass, CoG height, CoM offset,
zenith angle, wheel diameter, motor torque, IMU height) while the controller (classical or the trained model)
still believes your numbers — exactly the situation of a measurement error. Everything else is exact, no pushes.
A bar chart sorts the values by how much the worse side hurts (survival lost, falls, extra drift and tilt) and
the table can be saved as CSV. With the defaults the head CoM offset dominates by far: measure it carefully.

### Robot log vs. simulator (*Tools → Compare robot log with simulator*, or the Robot tab)
Load a run log fetched from the robot (*Get last run log*). Every 0.5 s along the run the simulator is put into
the logged state (tilt, rotation rates, ball speed; the commands already in flight for the actuator latency) and
driven with exactly the wheel commands the robot got; the plots overlay the real tilt (grey) and the predictions
(orange) and the summary gives the error after 0.5 s. This measures the model, independent of the controller.
**What explains the gap?** changes each value by ±x % and lists which change makes the simulator match the log
better (a hint which value to re-measure, not a full identification). *Make a test log from the simulator*
writes a log in the same format to try it without a robot. Moments where the robot was about to fall are
naturally hard to predict.

<img src="docs/img/app/log_replay.png" alt="Robot log versus simulator: real tilt in grey, simulator predictions in orange" width="720">

## 11. Plugins (add-ons)

Drop a `.py` file into `plugins/` and enable it in
*Tools → Plugin Manager*, where its settings can also be edited. Enabled plugins are loaded in the viewport
**and in every training subprocess**. Hooks: `reward_term`, `on_reset`, `on_step`
(`env.add_external_force(...)`, `env.set_target(...)`), `scene_xml`, `controller`, `gui_panel`, `gui_action`,
`setting`. A crashing hook is disabled with a logged traceback instead of killing training.
Observation channels are deliberately not pluggable (they are the ONNX/C++/Jetson contract).

Examples in `plugins/`: **wind gusts** (continuous random force), **heading-hold reward**, **slalom course**
(cones + automatic waypoint route), **sine-sweep controller** (motor verification), **power meter panel**.
Template:

```python
PLUGIN_INFO = {"name": "My plugin", "version": "1.0", "description": "What it does"}

def register(api):
    k = api.setting("gain", 1.0, "editable in the Plugin Manager")
    api.reward_term("calm_yaw", lambda env: -k * abs(env.last_raw["gyro"][2]))
```

---

## 12. Testing

```bash
python tests/test_smoke.py
```

Covers: distribution sampling & config round-trip; both omniwheel models with heightfield, dents, pushes and
targets; the validation rig transmission ratio; cold-start ONNX → onnxruntime → reload → generated C++
compiled with `g++ -Wall -Werror` and compared numerically; experiment ZIP; a short PPO run through the
real multiprocess `TrainingController` (episodes, frames, checkpoints, best-model ONNX); the classical
controller balancing with pushes and its C++ export matching Python over 400 stateful steps; behaviour
cloning + DAgger + curriculum difficulty; all example plugins (scene, reward, wind force, controller);
the Jetson package contents and generated config; every verification prediction, comparison and apply;
the stepper-bench model (stall, CSV round trip, latency identification) and its serial link against the
virtual Arduino (microstep-mismatch detection); the roller model balancing on the 50 cm ball; plain-language
error mapping; arduino-cli board detection and auto-connect; the robot agent end to end against the simulated
robot (access key, single client, path checks, live telemetry, an interactive test prompt, E-STOP and the
stop-on-disconnect safety); Python 3.6 compatibility of the robot-side scripts; the stepper-bench RL tasks and
baselines, a bench training run through the real worker (separate workspace, ONNX with the action metadata), the
DIY kit (the exported XML is a working motor model) and the trained-policy loop against the virtual Arduino;
the bench network exported as C (compared with Python) and the Jetson runner compiled against a JETGPIO mock that
simulates the TMC2208 + stepper on the bench pins (microsteps from MS1/MS2; encoder test, motor test, closed loop);
parameter uncertainty (perturbed copies, per-episode use, live change), the ground slope with rough ground (no
penetration, rolls downhill), IMU mounting tilt / stale samples / loop jitter, the head-shape options, and the
robot C++ runner compiled with `-Werror` stopping on NaN sensor values; the C++ implementation guide for three
policy shapes (default, masked inputs/outputs, torque mode) with its example program compiled and run;
observation memory (stacked frames, names, runner reset, C++ ring buffer); the robustness schedule (group
levels, nominal values while a group is off) and the reward shaping terms; project files and the schema
migration of old files; the sensitivity parameters and the log replay (a simulated run matches, a wrong CoM
offset shows a gap and is named as the cause); the training queue store.

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_wizard_and_com.py
```

Head CoM offset (config, MJCF, classical balance), sloped floor, the C++ export safety and self-test, wizard
criteria and session round trip, the push-recovery mission, and the wizard UI (head shape, realism options, live
uncertainty, ball-mass range kept, sim stays paused).

```bash
python tests/test_arduino_sketch.py
```

Compiles the bench Arduino sketch on the PC against a mock Arduino API (`tests/arduino_mock/`) and checks
that every profile matches the Python implementation sample by sample, the step rates match the microsteps,
and a `move` turns the (mock) shaft by exactly the requested revolutions.

```bash
QT_QPA_PLATFORM=offscreen MUJOCO_GL=osmesa python tests/test_gui_offscreen.py
```

Drives the full GUI headlessly: target picking, part selection + live property override, XML splice and
recompile, zenith slider rebuild, pause/scrub/live, validation rig, theme toggle, 4-agent grid, training
(with warm start) streamed into the grid, acknowledged worker requests, all exporters (incl. Jetson package,
screenshot, MP4 video), policy loading, MJCF/STL/URDF import + RL binding, classical controller balancing in
the viewport, menus, input validation, tooltips, presets, reset-tab, plugins (scene, panel, controller),
the verification dialog (predict / compare / apply), overlays, camera presets, headless mode and ESC reset,
the wiring diagrams, a sketch upload through a fake `arduino-cli`, the 3D-view failure panel and the software
rendering switch, the Robot tab against the simulated robot (mirrored into 3D + plots) and the bring-up wizard
running a test step on it; the sim not starting by itself; parameter uncertainty scheduled during a real
training run; the C++ export dialog with the implementation guide and the guide viewer; no group box, button or dock
title losing its "&"; the training banner (visible while training, progress in the window title, *finished* at the end);
the start window listing the run just made with its picture and opening it; mm fields storing metres; the help area;
fixed plot scales; project files (title, unsaved marker, save / open); undo / redo with the changed markers; the
training queue; the log-vs-simulator dialog.

**CI**: `.github/workflows/tests.yml` runs all four suites on every push (Ubuntu, Python 3.13, CPU PyTorch,
software OpenGL via OSMesa, Qt offscreen) with the pinned versions from `requirements-lock.txt`.

---

## 13. Engineering compromises & known limitations

* **Viewport rendering**: MuJoCo renders with its own OpenGL context off-screen and the frame is blitted
  into a native Qt widget. This avoids QOpenGLWidget FBO/context-sharing pitfalls across Windows/Linux/macOS
  at the cost of one GPU→CPU read-back per frame (≈1–3 ms at 1080p on a desktop GPU).
* **Parallel grid** is a multi-viewport grid (one small renderer per agent) rather than an 8-arena single
  scene, so each agent keeps its own randomised geometry.
* **Omniwheels**: stock MuJoCo cannot orient anisotropic contact friction, hence the Jacobian ("virtual")
  model for RL and the multi-roller model for fidelity checks. The roller model shows a ±5 % transmission ripple.
* **Dents** act through the convex hull (flat spots), not as concave pockets.
* **Odometry** (target observation on hardware) assumes no slip; while wheels slip it over-estimates
  distance — retrain with targets disabled for pure balancing if you do not need waypoints.
* **Multi-roller omniwheel model**: runs at ≤ 0.5 ms (about 8× slower than the virtual model) - use it for
  fidelity checks, not for training. At R = 0.25 m it delivers ~85–90 % of the ideal wheel→ball ratio (micro-slip
  at the sphere rollers), so hard-push recovery is somewhat weaker than in the virtual model: with full
  randomisation and pushes the classical controller survived 4 of 5 twenty-second runs (virtual model: 5 of 5).
  Balls under 18 cm radius are simulated at 0.25 ms and are less robust under pushes.
* **Simulated robot (Robot tab)**: tests that need a person (holding the robot still, turning wheels by hand,
  catching it) read CHECK there, because nobody holds the simulated robot. It is meant to rehearse the workflow.
* **Robot agent security**: plain TCP on your local network, protected by the access key, with a fixed command
  set (no shell) and uploads confined to the package folder. Do not expose port 8765 to the internet.
* **Passive fall time** is only weakly sensitive to the head CoG height with a 50 cm ball (the ball radius
  dominates), so the verification catalog uses it as a check, not to identify the CoG.
* **Parameter uncertainty** trains robustness to small errors, not to a different robot: the policy only sees the
  current sample, so it cannot tell which perturbed robot it is on (see the plan in `docs/gemini_review.md`).
* Policies are geometry-specific: retrain (or fine-tune from the session) after changing zenith angle,
  wheel size or ball radius.
