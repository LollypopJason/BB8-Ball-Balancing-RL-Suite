# Trained stepper bench on the Jetson Nano

One program runs your trained network on the real motor: it reads the AS5600, asks the network for a speed
100 times per second and makes the step pulses. Nothing else is needed (your `jetgpio_edge.c` and
`TMC2208_Driver.c` are not used by it).

## 1. Export (PC)

App → model **Stepper Bench** → tab *Stepper Bench* → *Train this bench* → **Export for the Jetson (C)…**
Copy the folder `bench_jetson` to the Jetson.

## 2. Wiring (= your TMC2208_Driver.h, nothing to configure)

| | Jetson pin |
|---|---|
| TMC2208 STEP / DIR / EN | 38 / 40 / 7 |
| TMC2208 MS1 / MS2 | 36 / 37 - the program sets the microsteps the network was trained with |
| AS5600 SDA / SCL | 3 / 5 |
| AS5600 VCC / GND | **3.3 V** (pin 1) / GND - not 5 V, the Jetson pins are 3.3 V only |
| AS5600 DIR | 35 (held LOW by the program) |
| AS5600 OUT (pin 33) | not used any more |

Check the encoder is seen: `sudo i2cdetect -y -r 1` must show `36`.

### Analog encoder instead of I²C (`--encoder analog`)

The AS5600 OUT pin gives 0–3.3 V for 0–360°. The Jetson has **no analog inputs** (pin 33 and every other header
pin is digital), so the voltage goes through an SPI ADC. This uses no I²C bus.

| MCP3208 (12 bit) or MCP3008 (10 bit) | Connect to |
|---|---|
| VDD and VREF | Jetson 3.3 V (the same 3.3 V as the AS5600: the reading is then ratiometric) |
| AGND, DGND | GND |
| CLK / DOUT / DIN / CS | Jetson pin 23 (SCK) / 21 (MISO) / 19 (MOSI) / 24 (CS0) |
| CH0 | AS5600 OUT |

Enable SPI once: `sudo /opt/nvidia/jetson-io/jetson-io.py` → *Configure 40-pin header* → *spi1*, reboot;
`/dev/spidev0.0` must exist. Run with:

```bash
sudo ./bench_policy_runner --encoder analog --adc mcp3208 --adc-ch 0 --mode test-encoder
```

Each reading is the median of 3 conversions, so a sample caught while the output jumps from 3.3 V to 0 V at the
360°/0° wrap is ignored instead of becoming a speed spike. The analog pin has no magnet status: check the angle by
turning the shaft in `--mode test-encoder`. Select the same encoder in the app (Bench tab → *Encoder*) before
training, so the simulator trains with the ADC's resolution (a 10-bit MCP3008 has a 4× coarser angle step).

## 3. Build and run (Jetson)

```bash
make
sudo ./bench_policy_runner --mode test-encoder
sudo ./bench_policy_runner --mode test-motor
sudo ./bench_policy_runner
```

1. **test-encoder** - motor off. Turn the shaft by hand: angle and turns must follow, magnet "ok".
2. **test-motor** - turns ±5 and ±15 rad/s for 1 s each; every ratio must be about **1.00**.
3. **run** - the trained network for 30 s with random targets, like in training.

4. **test-limits** - how fast and how hard your motor can accelerate without losing steps (see section 4).

All options, defaults, safety stops and exit codes: section 5 below (`--help` prints them too).

The motor stops by itself on Ctrl-C, when it stalls, when the AS5600 stops answering and when the shaft gets more
than 10 turns away from its target. On exit the driver is switched off (EN high).

## 4. It stalls (often right after the first target)

The network only knows the motor it was trained on: the simulated JK42HS40 with full torque, commands up to
60 rad/s and speed changes of up to 40 rad/s every 10 ms (4000 rad/s²; in practice it uses 1000–2300 rad/s²
and goes to 60 rad/s on every move). If your driver current (TMC2208 Vref), supply voltage or wheel make the
real motor weaker, it loses steps when the network accelerates, and the stall guard stops it. The first move
can still work and a later one fail: the next move usually reverses direction, starting from a hold.

1. Compare with the hand-written controller (gentler: 300 rad/s², max 40 rad/s):
   `sudo ./bench_policy_runner --controller ramp`. If that runs and the network does not, it is this.
2. Measure what your motor follows (about a minute, the shaft turns both ways):

   ```bash
   sudo ./bench_policy_runner --mode test-limits
   ```

   It ramps to 10…60 rad/s with 250…4000 rad/s² in both directions and counts the steps that were sent against
   what the encoder saw. It prints the safe limits and two ways to use them:
3. **Right away:** cap the network, e.g. `sudo ./bench_policy_runner --max-speed 16 --max-accel 2400`. The network
   sees the capped command as its previous command, so it keeps working, but it was trained for a faster motor.
4. **Properly:** in the app, *Bench tab → Train this bench*: set *Max speed* and *Max acceleration* to the printed
   values (and *Weakest motor* lower if you want more margin), train, export again. The limits go into the exported
   C code with the network.

Also check the obvious: 12–24 V supply that does not sag, TMC2208 Vref set for the motor current, and the
`--log run.csv` of the failing run (*Stepper Bench → Import real log* shows command vs. shaft).

## 5. Command line reference

`bench_policy_runner` (this folder, from *Bench tab → Export for the Jetson (C)…*) runs the trained network (or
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
