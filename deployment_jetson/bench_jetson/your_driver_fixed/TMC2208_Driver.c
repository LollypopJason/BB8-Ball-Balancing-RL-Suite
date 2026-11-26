/*
 * Jetson Nano + TMC2208 stepper helpers using JETGPIO.
 * Fixes: configure_stepper() returns a value on success, failures return -1 without shutting JETGPIO down
 * behind the caller's back, initial DIR matches the comment, microstep comment / steps per revolution.
 */
#include <stdio.h>
#include <stdbool.h>
#include <unistd.h>
#include <jetgpio.h>
#include "TMC2208_Driver.h"

void step_motor(int steps, int direction)
{
    gpioWrite(DIR_A_PIN, direction);     /* 1 = CW, 0 = CCW (swap if your motor turns the other way) */
    usleep(10);                          /* DIR must be stable before the first STEP */
    for (int i = 0; i < steps; i++) {
        gpioWrite(STEP_A_PIN, 1);
        usleep(STEP_DELAY_US);
        gpioWrite(STEP_A_PIN, 0);
        usleep(STEP_DELAY_US);
    }
}

int configure_stepper(void)
{
    const int pins[5] = {STEP_A_PIN, DIR_A_PIN, EN_A_B_C_PIN, MS1_A_PIN, MS2_A_PIN};
    const char *names[5] = {"STEP", "DIR", "EN", "MS1", "MS2"};
    for (int i = 0; i < 5; i++) {
        int ret = gpioSetMode(pins[i], JET_OUTPUT);
        if (ret < 0) {
            printf("Failed to configure %s (pin %d): %d\n", names[i], pins[i], ret);
            return -1;
        }
    }
    return 0;
}

void initialize_stepper(void)
{
    gpioWrite(STEP_A_PIN, 0);
    gpioWrite(DIR_A_PIN, 0);             /* DIR LOW (as the comment always said) */
    gpioWrite(EN_A_B_C_PIN, 1);          /* disabled while setting up */
    gpioWrite(MS2_A_PIN, 0);
    gpioWrite(MS1_A_PIN, 0);             /* MS2 = MS1 = LOW -> 1/8 microsteps = 1600 steps/rev */
    usleep(1000);
    gpioWrite(EN_A_B_C_PIN, 0);          /* EN is active LOW: enable */
    printf("Motor enabled (1/8 microsteps, %d steps per revolution)\n", STEPS_PER_REV);
}

void stepper_dir_CW(void) { gpioWrite(DIR_A_PIN, 1); }
void stepper_dir_CCW(void) { gpioWrite(DIR_A_PIN, 0); }

void stepper_ms_conf(int MS1_state, int MS2_state)
{
    gpioWrite(MS2_A_PIN, MS2_state);
    gpioWrite(MS1_A_PIN, MS1_state);
}

void enable(bool state)
{
    gpioWrite(EN_A_B_C_PIN, state ? 0 : 1);
}
