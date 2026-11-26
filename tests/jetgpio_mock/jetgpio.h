/* Host-side stand-in for JETGPIO (only the calls bench_policy_runner.c uses). Behind it: a simulated TMC2208 +
 * stepper that turns one microstep per rising edge on STEP (pin 38), direction from DIR (pin 40), microsteps
 * from MS1/MS2 (pins 36/37, TMC2208 standalone table), only while EN (pin 7) is LOW. */
#ifndef JETGPIO_MOCK_H
#define JETGPIO_MOCK_H
#define JET_INPUT 0
#define JET_OUTPUT 1
int gpioInitialise(void);
void gpioTerminate(void);
int gpioSetMode(unsigned gpio, unsigned mode);
int gpioRead(unsigned gpio);
int gpioWrite(unsigned gpio, unsigned level);
double jetgpio_mock_shaft_angle(void);
#endif
