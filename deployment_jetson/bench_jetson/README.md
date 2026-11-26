# Trained stepper-bench policy on the Jetson Nano (C, JETGPIO)

This folder runs the network you trained in the app (*Stepper Bench* tab → *Train this bench*) on the Jetson,
closed loop on the real motor:

```
AS5600 angle ─► unwrap + speed filter ─► observation ─► bench_policy_forward() ─► speed command [rad/s]
     ▲                                                                                  │
 magnet on shaft ◄── stepper ◄── TMC2208 STEP/DIR ◄── step-pulse thread (JETGPIO) ◄─────┘   100 times per second
```

| File | |
|---|---|
| `bench_policy.h`, `bench_policy.c` | **Generated** by the app from your trained network: the network itself and every constant needed to feed it exactly like the simulator did (input order and scaling, how the action changes the speed command, encoder filter, goal ranges, the microsteps it was trained with). |
| `bench_policy_runner.c` | The program: STEP/DIR/EN through JETGPIO, AS5600 over I²C (or its PWM pin), 100 Hz loop, targets, logging, safety stops. |
| `Makefile` | `make` → `bench_policy_runner` |

Export: *Stepper Bench* tab → **Export for the Jetson (C)…**, or `python bench_c_export.py` in the repository.

## Build (on the Jetson)

JETGPIO must be installed (it provides `jetgpio.h` and `libjetgpio.so` - the same library your current test
program links with `-ljetgpio`). Then:

```bash
make
```

## Wiring

| Signal | Jetson 40-pin header | Note |
|---|---|---|
| TMC2208 STEP | any free GPIO, pass it as `--step` | e.g. pin 32 |
| TMC2208 DIR | pin 35 (`--dir` to change) | as in your test program |
| TMC2208 EN | optional, `--en` | active low; lets the program switch the motor off on exit |
| TMC2208 VIO / GND | 3.3 V (pin 1 or 17) / GND | Jetson GPIOs are 3.3 V |
| AS5600 SDA / SCL | pins 3 / 5 (`/dev/i2c-1`) | **recommended way to read the encoder** |
| AS5600 VCC / GND / DIR | 3.3 V / GND / GND | never 5 V: the Jetson pins are not 5 V tolerant |
| AS5600 OUT (alternative) | pin 33, `--encoder pwm` | only after switching OUT to PWM mode, see below |

If the encoder sits behind a TCA9548A multiplexer (like on the robot): `--mux 0x70 --mux-channel 0`.

**I²C or the OUT pin?** Over I²C the angle is read fresh every 10 ms, exact to 12 bits, with a magnet check.
The OUT pin is an **analog voltage by default**; it only gives a PWM signal after the AS5600's CONF register has
been changed over I²C - so you need the I²C wires anyway. In PWM mode a new angle arrives only every 8.7 ms
(115 Hz) and timing jitter of the edge interrupts costs resolution. Use I²C unless you have a reason not to.

## Microsteps

The step pulses come from a software thread (one CPU core, real-time priority). It is good for about 20 000
steps/s. With 16 microsteps that is 39 rad/s; the policy may command up to 60 rad/s and is then limited (the
program warns). For the full range use **8 microsteps**: on a TMC2208 in standalone mode MS1 = MS2 = LOW. Set
*Microsteps = 1/8* in the app's bench setup **before training**, so the network is trained for the bench you have.

## Run - in this order

```bash
sudo ./bench_policy_runner --mode test-encoder
```
Motor untouched. Turn the shaft by hand: angle, turns and speed must follow smoothly, magnet "ok".

```bash
sudo ./bench_policy_runner --step 32 --mode test-motor
```
Spins ±5 and ±15 rad/s for 1 s each and compares with the encoder: ratio ≈ 1.00. ≈ 2 or ≈ 0.5 means the driver
uses other microsteps than the program thinks.

```bash
sudo ./bench_policy_runner --step 32 --controller ramp --targets 1,-1,0.5 --hold 3
```
The hand-written baseline: the shaft turns to +1, −1 and +0.5 turns.

```bash
sudo ./bench_policy_runner --step 32 --seconds 30 --log run.csv
```
Your trained network with random targets like in training. `--targets` / `--hold` for fixed ones (turns for the
position task, rad/s for the speed task).

Every run starts with a short spin at +3 rad/s to find the encoder direction (`--encoder-sign +1` skips it). The
program stops the motor on Ctrl-C, when the encoder stops answering, when the motor stalls (command > 3 rad/s but
the shaft turns less than a quarter of that for 0.3 s; `--no-stall-stop` disables this) and when the shaft runs
more than 10 turns away from the target. The log can be loaded in the app (*Stepper Bench* → *Import real log…*).

## Your own TMC2208 driver code

This program only needs STEP, DIR and (optionally) EN. If your `TMC2208_Driver` sets the current or the
microsteps over UART (`configure_stepper()` / `initialize_stepper()`), run that once before this program, or call
it at the start of `main()` - and make the microsteps match the training.
