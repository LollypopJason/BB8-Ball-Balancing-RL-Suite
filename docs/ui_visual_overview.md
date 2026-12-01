# UI visual overview

How to make the app look cleaner without turning it into something else. It is an engineering tool: dense forms,
live plots and a 3D view are the right shape for it. The goal is that every value is readable, every control
shows its state, and colour means something. No cards, gradients or animations.

The review was done on real screenshots of every tab, the wizard and the dialogs, in both themes (rendered
headless with the same code the app runs). Part 1 lists what was broken and is now fixed. Part 2 is the list of
small improvements that keep the look, for you to pick from.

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

## Part 2 – Recommended next (small changes, same look)

Ordered by value for the effort. None of these are done yet; tell me which ones you want.

### P1 · One meaning per colour (small)

Orange currently marks group titles, the selected tab, the wizard button, *Train* and *Start*; blue marks toggles,
selection, sliders and primary buttons. Everything is accented, so nothing stands out.

| Colour | Use it only for |
|---|---|
| Orange `#ff8a1f` (BB-8) | The one primary action on a screen (*Train*, *Start*, *Export*) and the app identity. |
| Blue `#35a7ff` | State and selection: checked toggles, selected tab, focus, slider fill. |
| Green / red | OK and danger (E-STOP, *Reset & Kill*, safety stop). |
| Text / muted | Everything else, including group titles (semibold text colour instead of orange). |

Effect: on every tab the button you are meant to press is the only orange thing.

### P2 · Units and number format (small)

* Lengths below 1 m in mm: `0.0580 m` → `58.0 mm`, `0.0850 m` → `85.0 mm` (the wizard already does this; the
  config tabs do not).
* Fixed decimals per quantity (mass 2 decimals, angles 1, friction 4) instead of per widget.
* Numbers right-aligned in their fields so digits line up down a column.
* This also fixes the last clipped values: the five-decimal friction rows on the Randomization tab
  (*Lateral roller resistance*, *Rolling resistance*) are still a few pixels too wide at the default dock width.

### P3 · Aligned label column per tab (small)

Each group sizes its own label column, so the field column jumps left and right between groups
(*Ball* vs *Omniwheels* on the Randomization tab). One shared label width per tab gives one straight edge.

### P4 · One toolbar row and one icon style (medium)

The toolbar takes two rows; the second is mostly read-only resource numbers. Move *CPU / RAM* readings and the
governor settings into the status bar (it now only shows short messages such as "Mode: single"). Replace the mixed Unicode glyphs
(⟲ ➜ ☀ ⛔ 🧭 📷 👁) with one monochrome icon set, or plain text. Gains one row of vertical space for the 3D view.

### P5 · Plots that read like instruments (small)

* x-axis label `time [s]` on the bottom telemetry plot (the axes are linked).
* Legend as one row above each plot instead of a column on top of the data.
* Optional fixed y-ranges per plot (tilt ±5°, wheel speed ±45 rad/s) so a quiet signal does not look like noise
  blown up to full height.

### P6 · Shorter config tab names (small)

Seven tabs do not fit the dock. *Terrain*, *Episode*, *Training*, *Bench* (full names as tooltips) fit five or six
without scrolling.

### P7 · Help where you look (medium)

"Hover any field for help." repeats on every tab, and tooltips disappear when the mouse moves. A small help
area at the bottom of the config dock that shows the description of the focused field (like a property inspector)
keeps the explanation on screen while you type the value.

### P8 · Leftover hard-coded colours (small)

The Robot tab's E-STOP and prompt box use fixed dark colours; the prompt box is wrong in the light theme. Move
them to theme tokens like the rest.

### P9 · Type scale (small)

Everything is 12 px today. Three sizes are enough: 11 px secondary text, 12 px body, 14 px section headers, plus
a monospace font for channel names and code (already used in the C++ guide).

### What to keep

The dark default theme, the BB-8 orange, the dock layout with the 3D view in the centre, dense forms. These suit
the work. If you want to see P1 or P4 before any code changes, they can be mocked up in Figma first.

---

## Theme tokens (current)

Defined once in `config_and_distributions.THEMES`; the stylesheet and all plots use them.

| Token | Dark | Light | Role |
|---|---|---|---|
| `bg` | `#111419` | `#f2f4f8` | window background |
| `panel` / `panel2` | `#181d25` / `#202632` | `#ffffff` / `#eaedf3` | groups / input fields |
| `border` | `#2e3748` | `#cbd2de` | outlines |
| `text` / `muted` | `#e2e7f0` / `#8b97ab` | `#1a2232` / `#5a667a` | text / secondary text |
| `accent` | `#ff8a1f` | `#d96800` | BB-8 orange (see P1) |
| `accent2` | `#35a7ff` | `#0b6bcb` | state and selection |
| `ok` / `danger` | `#3ccf7e` / `#e5484d` | `#1b8a4b` / `#c62828` | status |
