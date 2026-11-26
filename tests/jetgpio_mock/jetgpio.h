/* Host-side stand-in for JETGPIO (only the calls used by bench_policy_runner.c). The "hardware" behind it is a
 * simulated stepper that turns one microstep per rising edge on the STEP pin (direction from the DIR pin) and an
 * AS5600 whose PWM output frames are fed to the edge callback. Pins / microsteps come from environment variables
 * MOCK_STEP_PIN, MOCK_DIR_PIN, MOCK_PWM_PIN, MOCK_MICROSTEPS, MOCK_PWM_HZ. */
#ifndef JETGPIO_MOCK_H
#define JETGPIO_MOCK_H
#define JET_INPUT 0
#define JET_OUTPUT 1
#define RISING_EDGE 1
#define FALLING_EDGE 2
#define EITHER_EDGE 3
int gpioInitialise(void);
void gpioTerminate(void);
int gpioSetMode(unsigned gpio, unsigned mode);
int gpioRead(unsigned gpio);
int gpioWrite(unsigned gpio, unsigned level);
int gpioSetISRFunc(unsigned gpio, unsigned edge, unsigned debounce, unsigned long *timestamp, void (*f)());
double jetgpio_mock_shaft_angle(void);
long long jetgpio_mock_steps(void);
#endif
