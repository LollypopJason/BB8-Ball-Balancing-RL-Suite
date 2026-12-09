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

Useful options: `--targets 1,-1,0.5 --hold 3` (fixed targets in turns), `--seconds 60`,
`--controller ramp` (the hand-written controller, to compare), `--log run.csv` (load it in the app:
*Stepper Bench → Import real log*). `--help` lists everything.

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
4. **Properly:** in the app, *Bench tab → Train this bench*: set *Max speed* and *Max speed change* to the printed
   values (and *Weakest motor* lower if you want more margin), train, export again. The limits go into the exported
   C code with the network.

Also check the obvious: 12–24 V supply that does not sag, TMC2208 Vref set for the motor current, and the
`--log run.csv` of the failing run (*Stepper Bench → Import real log* shows command vs. shaft).
