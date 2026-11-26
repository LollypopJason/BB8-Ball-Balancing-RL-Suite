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
