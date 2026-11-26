#ifndef TMC2208_Driver_h__
#define TMC2208_Driver_h__

#include <stdbool.h>

/*
 * Physical Jetson Nano header pins
 * Pin 40 -> TMC2208 DIR_A
 * Pin 38 -> TMC2208 STEP_A
 * Pin 37 -> MS2_A
 * Pin 36 -> MS1_A
 * Pin 7  -> TMC2208 EN_A_B_C (active LOW)
 * Pin 6  -> GND
 */
#define DIR_A_PIN     40
#define STEP_A_PIN    38
#define MS2_A_PIN     37
#define MS1_A_PIN     36
#define EN_A_B_C_PIN   7

/*
 * TMC2208 standalone microsteps (MS2, MS1): LOW,LOW = 1/8 | LOW,HIGH = 1/2 | HIGH,LOW = 1/4 | HIGH,HIGH = 1/16.
 * initialize_stepper() sets LOW,LOW -> 1/8 -> 200 * 8 = 1600 steps per revolution (was 1500).
 */
#define MICROSTEPS    8
#define STEPS_PER_REV (200 * MICROSTEPS)

/*
 * Half-period of STEP in microseconds. Note: usleep() on Linux sleeps ~60-100 us LONGER than asked, so
 * 100 us gives ~2500-3000 steps/s instead of 5000, and the speed jitters. Fine for tests; for smooth fast
 * motion use bench_policy_runner (it generates the pulses in a dedicated thread).
 */
#define STEP_DELAY_US 100

void step_motor(int steps, int direction);
int configure_stepper(void);          /* 0 = OK, -1 = a pin could not be set up */
void initialize_stepper(void);
void stepper_dir_CW(void);
void stepper_dir_CCW(void);
void stepper_ms_conf(int MS1_state, int MS2_state);
void enable(bool state);

#endif  // TMC2208_Driver_h__
