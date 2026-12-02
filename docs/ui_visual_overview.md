# UI visual overview

How to make the app look cleaner without turning it into something else. It is an engineering tool: dense forms,
live plots and a 3D view are the right shape for it. The goal is that every value is readable, every control
shows its state, and colour means something. No cards, gradients or animations.

The review was done on real screenshots of every tab, the wizard and the dialogs, in both themes (rendered
headless with the same code the app runs). Part 1 lists what was broken and is now fixed. Part 2 lists the small
improvements that keep the look (all done). Part 3 covers the start window and the training banner.

---

## Part 1 – Fixed now (these were bugs, not taste)

![Before and after: main window](img/ui/main_before_after.png)

| # | Problem | What you saw | Fix |
|---|---|---|---|
| 1 | **Checkboxes were invisible.** A style rule gave the indicator a size but no border or fill. | Options such as *Variable Ground Texture* or *Auto-reset on fall* looked like plain text; you could not see whether they were on. | Drawn indicator with a border, a filled blue box and a tick when on, a muted look when disabled. Also for the plugin list. |
| 2 | **Every label painted a darker box** over its group (the global `QWidget` background applied to labels too). | Patchwork rectangles behind every field name. | Labels and checkboxes are transparent. |
| 3 | **Arrow buttons were blank**: spinbox up/down, the tab scroll arrows, the light-theme combo arrow. | Hidden config tabs (*Network & Training*, *Stepper Bench*, *Inspector*) could not be reached by clicking. | Small chevron icons in the theme colours. |
| 4 | **"&" in titles became an underscore** (Qt reads it as a keyboard shortcut). 17 places. | "Mission _Overall Robustness Preset", "CoM _mass", "Telemetry  Training". | Escaped; a test now fails if one comes back. |
| 5 | **Sideways scrolling** in the config dock (5 tabs), the Robot tab and wizard steps 3, 5, 7, 8. | Values cut off at the right edge; in step 5 two of the four preset buttons were off-screen. | The rows that forced the width now fit: wizard intro text wraps, long combos shrink, button rows wrap to two lines, head inertia unit moved to the label, distribution fields without arrow buttons (type the value or use the mouse wheel). |
| 6 | Plots in the Stepper Bench and Robot tabs ignored the theme. | Black plots inside the light theme. | All plots follow the theme, also ones created later. |
| 7 | *Training Progress* showed five empty plots before training. | Looked broken. | A one-line explanation until the first episode arrives. |
| 8 | Telemetry legends sat on top of the curves. | Lines and legend text mixed. | Legend has a semi-transparent background. |
| 9 | A dark empty box in the second toolbar row (a spacer painting the window colour). | | Transparent. |
| 10 | Wizard header still said "Setup & Training Wizard". | Two names for one thing. | "Training setup wizard", as in the menu. |

![Config tabs before and after](img/ui/config_before_after.png)

![Wizard step 5 before and after](img/ui/wizard_before_after.png)

![Checkboxes and arrows before and after](img/ui/controls_before_after.png)

---

## Part 2 – Improvements (done)

All nine items from the first version of this document are now in the app.

![After the improvements](img/ui/main_after_p.png)

| # | Change | Where to see it |
|---|---|---|
| P1 | **One meaning per colour.** Orange only marks the primary action (*Start*, *Train*, *Open*) and the running-training banner. Blue is state and selection (checked toggles, the selected tab's underline, sliders, focus). Group titles and badges are plain text colour. | Every tab |
| P2 | **Lengths in mm** with one decimal (58.0 mm instead of 0.0580 m); the configuration is still stored in metres. Numbers are right-aligned. Randomisation ranges read `2.0000 – 3.0000 kg` instead of `min … max …`, which also ended the clipped five-decimal rows. | Robot, Terrain, Randomization tabs |
| P3 | **One label column per tab**: the fields of all groups start at the same x. | Config dock |
| P4 | **One toolbar row, no emoji.** CPU limit, RAM ceiling, the resource readout and the theme switch moved to the status bar; buttons are plain text. | Window top and bottom |
| P5 | **Plots like instruments.** The legend is part of each plot's title line, the bottom axis reads `time [s]`, and *Fixed scales* keeps tilt ±10°, wheel speed ±45 rad/s, torque ±0.5 N·m, gyro ±1.5 rad/s. | Live Telemetry |
| P6 | **Short tab names** (*Terrain, Episode, Training, Bench*), full description as tooltip. | Config dock |
| P7 | **Help area** at the bottom of the config dock: the name and description of the field under the mouse or with focus. Replaces "Hover any field for help". | Config dock |
| P8 | Robot tab E-STOP and prompt box use theme colours (were fixed dark colours). | Robot (Jetson) tab |
| P9 | **Type scale**: 16 / 13 / 12 / 11 px for title, section, body and secondary text. | Everywhere |

The window's minimum width dropped from 1618 to 1509 px (fits a 1920-px screen at 125 % scaling); on smaller
screens the side panels can be closed or floated. Long status texts wrap or are cut instead of widening the window.

## Part 3 – Start window and visible training

### Start window

Opens with the app, like the welcome screen of a CAD program (turn it off with the checkbox at the bottom;
*File → Start window…*, Ctrl+Shift+N, brings it back).

![Start window](img/ui/start_window.png)

* **New**: a new BB-8 model (factory defaults), the training setup wizard, or the stepper bench.
* **Open**: a configuration file or a session folder from anywhere.
* **Saved sessions**: a file-manager view of everything you trained.
  * Places on the left: *Recent*, *Training sessions*, *Stepper bench sessions*, *Wizard sessions*,
    *Configuration presets*, plus any folder you add.
  * *Icons* view with a picture of the model (saved when a run starts or a session is saved), or *Details* view
    with sortable columns: modified, progress, steps, episodes, recent survival, model.
  * The panel on the right shows the selected session: picture, progress bar, status (*finished* or *stopped at
    42 %*), episodes, recent survival and falls, saved models, model, algorithm, network, uncertainty.
  * *Open* loads it (Start then continues from its last model), *Open and continue training* starts right away.
    Double-click opens; right-click or F2 renames (the name is stored in the session; the folder keeps its
    name); Del deletes after a confirmation.

### Training you cannot miss

While a run is active a banner sits above the 3D view (in every view mode):

![Training banner](img/ui/training_banner.png)

* What it is doing: *Warm start* (with the phase), *Training*, *Paused* (amber border), *Stopping*.
* A progress bar, steps done of total with %, steps/s, time left, time running.
* Episodes so far, curriculum difficulty, and the last evaluation (survival, falls, *new best*).
* *Training console* (the live agent view; *Back to 3D view* returns), *Pause training*, *Stop training*.
  (Later round: *Show progress* was replaced by the console, the time left is smoothed over the last minute, and
  everything belonging to the run is outlined in the banner colour.)
* The window title shows `Training 42 %`, so it is visible in the task bar too.
* When the run ends the banner says so (*Training finished*, *Training stopped with an error*, *Training
  killed*) until you dismiss it.

## Part 4 – Buttons

Buttons looked almost like the input fields next to them, disabled buttons barely differed from enabled ones,
and toolbar buttons had no border at all. Now there are three tiers you can tell apart at a glance:

| Tier | Looks like | Used for |
|---|---|---|
| Main action | Orange fill, bold | One per panel: *Start*, *Train*, *Next*, *Open* in the start window |
| Important | Blue fill and border, bold | Actions that apply, connect, run or stop: *Run sim*, *Stop*, *Connect*, *Apply properties*, *Apply XML & Recompile*, *Simulate episode*, *Run on the real bench*, *Send trained policy*, *Compare*, *Upload* |
| Optional | Raised grey with a clear border, normal weight | Everything else (exports, presets, pause/resume, reset, show in folder) |
| Disabled | Flat, grey text | Any tier while it cannot be used |
| Danger | Red | *Reset & kill workers*, *E-STOP*, *Stop motor* |

![Buttons in both themes](img/ui/buttons.png)

## Theme tokens (current)

Defined once in `config_and_distributions.THEMES`; the stylesheet and all plots use them.

| Token | Dark | Light | Role |
|---|---|---|---|
| `bg` | `#111419` | `#f2f4f8` | window background |
| `panel` / `panel2` | `#181d25` / `#202632` | `#ffffff` / `#eaedf3` | groups / input fields |
| `border` | `#2e3748` | `#cbd2de` | outlines |
| `text` / `muted` | `#e2e7f0` / `#8b97ab` | `#1a2232` / `#5a667a` | text / secondary text |
| `accent` | `#ff8a1f` | `#d96800` | BB-8 orange: primary action, running training |
| `accent2` | `#35a7ff` | `#0b6bcb` | state and selection; labels of settings changed from the default |
| `btn_top` / `btn_border` | `#353f52` / `#5a677f` | `#ffffff` / `#8f9bb0` | optional buttons |
| `imp_top` / `imp_border` | `#235a8f` / `#5cb8ff` | `#e6f1fd` / `#0b6bcb` | important buttons |
| `dis_bg` / `dis_text` | `#1a1f27` / `#5c6779` | `#eef0f4` / `#a6aebb` | disabled buttons |
| `ok` / `danger` | `#3ccf7e` / `#e5484d` | `#1b8a4b` / `#c62828` | status |
| `warn` / `warn_bg` | `#ffb300` / `#2e2408` | `#a86400` / `#fff4d6` | paused training, robot prompts |
