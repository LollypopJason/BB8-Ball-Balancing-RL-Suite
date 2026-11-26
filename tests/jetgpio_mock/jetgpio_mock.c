#define _GNU_SOURCE
#include "jetgpio.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int step_pin = -1, dir_pin = -1, pwm_pin = -1, microsteps = 16;
static double pwm_hz = 115.0;
static atomic_int step_level = 0, dir_lvl = 0, pwm_level = 0, running = 0;
static atomic_llong steps = 0;
static pthread_t isr_thread;
static unsigned long *isr_ts;
static void (*isr_fn)();

static int env(const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; }
static long long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

int gpioInitialise(void)
{
    step_pin = env("MOCK_STEP_PIN", 32);
    dir_pin = env("MOCK_DIR_PIN", 35);
    pwm_pin = env("MOCK_PWM_PIN", 33);
    microsteps = env("MOCK_MICROSTEPS", 16);
    pwm_hz = env("MOCK_PWM_HZ", 115);
    atomic_store(&running, 1);
    return 0;
}

double jetgpio_mock_shaft_angle(void) { return atomic_load(&steps) * 2.0 * M_PI / (200.0 * microsteps); }
long long jetgpio_mock_steps(void) { return atomic_load(&steps); }

int gpioSetMode(unsigned gpio, unsigned mode) { (void)gpio; return mode <= 1 ? 0 : -1; }
int gpioRead(unsigned gpio) { return (int)gpio == pwm_pin ? atomic_load(&pwm_level) : 0; }

int gpioWrite(unsigned gpio, unsigned level)
{
    if ((int)gpio == dir_pin) atomic_store(&dir_lvl, (int)level);
    if ((int)gpio == step_pin) {
        if (level && !atomic_load(&step_level)) atomic_fetch_add(&steps, atomic_load(&dir_lvl) ? -1 : 1);
        atomic_store(&step_level, (int)level);
    }
    return 0;
}

static void sleep_ns(long long ns)
{
    struct timespec t = {ns / 1000000000LL, ns % 1000000000LL};
    nanosleep(&t, NULL);
}

static void *isr_main(void *arg)
{
    (void)arg;
    const double period = 1e9 / pwm_hz;            /* AS5600 PWM frame: 128 + angle + 128 clocks of 4351 */
    while (atomic_load(&running)) {
        double a = fmod(jetgpio_mock_shaft_angle(), 2 * M_PI);
        if (a < 0) a += 2 * M_PI;
        int raw = (int)(a / (2 * M_PI) * 4096) % 4096;
        long long high = (long long)((128 + raw) / 4351.0 * period);
        atomic_store(&pwm_level, 1);
        *isr_ts = (unsigned long)now_ns();
        isr_fn();
        sleep_ns(high);
        atomic_store(&pwm_level, 0);
        *isr_ts = (unsigned long)now_ns();
        isr_fn();
        sleep_ns((long long)period - high);
    }
    return NULL;
}

int gpioSetISRFunc(unsigned gpio, unsigned edge, unsigned debounce, unsigned long *timestamp, void (*f)())
{
    (void)edge;
    (void)debounce;
    if ((int)gpio != pwm_pin) return -1;
    isr_ts = timestamp;
    isr_fn = f;
    return pthread_create(&isr_thread, NULL, isr_main, NULL) == 0 ? 0 : -1;
}

void gpioTerminate(void)
{
    if (atomic_exchange(&running, 0) && isr_fn) pthread_join(isr_thread, NULL);
}
