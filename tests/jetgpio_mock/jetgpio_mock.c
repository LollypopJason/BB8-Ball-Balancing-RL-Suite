#include "jetgpio.h"
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <stdatomic.h>

enum { STEP = 38, DIR = 40, EN = 7, MS1 = 36, MS2 = 37 };
static atomic_int level[41];
static atomic_llong microsteps_done;          /* in 1/16 microsteps, so 2/4/8/16 all stay integers */

int gpioInitialise(void) { atomic_store(&level[EN], 1); return 0; }
void gpioTerminate(void) {}
int gpioSetMode(unsigned gpio, unsigned mode) { return gpio <= 40 && mode <= 1 ? 0 : -1; }
int gpioRead(unsigned gpio) { return gpio <= 40 ? atomic_load(&level[gpio]) : 0; }

static int microsteps(void)                   /* TMC2208: MS2 MS1 = 00 -> 8, 01 -> 2, 10 -> 4, 11 -> 16 */
{
    static const int table[4] = {8, 2, 4, 16};
    return table[atomic_load(&level[MS1]) | (atomic_load(&level[MS2]) << 1)];
}

/* Optional weak motor for tests: JETGPIO_MOCK_MAX_RADS = the fastest the rotor can follow; steps that come
 * faster than that are lost (the rotor falls behind the field, as a stepper does when it loses synchronisation). */
static double max_rads(void)
{
    static double v = -1.0;
    if (v < 0) {
        const char *e = getenv("JETGPIO_MOCK_MAX_RADS");
        v = e ? atof(e) : 0.0;
    }
    return v;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int gpioWrite(unsigned gpio, unsigned lv)
{
    static double last = 0.0, tokens = 0.0;
    if (gpio > 40) return -1;
    int was = atomic_exchange(&level[gpio], (int)(lv != 0));
    if (gpio == STEP && lv && !was && !atomic_load(&level[EN])) {
        double lim = max_rads() * 200.0 * microsteps() / (2.0 * M_PI);     /* microsteps per second */
        if (lim > 0) {                       /* token bucket: short bursts are fine, a higher average rate is not */
            double t = now_s();
            tokens = fmin(tokens + (t - last) * lim, 16.0);
            last = t;
            if (tokens < 1.0) return 0;      /* too fast: this step is lost */
            tokens -= 1.0;
        }
        atomic_fetch_add(&microsteps_done, (atomic_load(&level[DIR]) ? -1 : 1) * (16 / microsteps()));
    }
    return 0;
}

double jetgpio_mock_shaft_angle(void) { return atomic_load(&microsteps_done) * 2.0 * M_PI / (200.0 * 16); }
