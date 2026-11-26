#include "jetgpio.h"
#include <math.h>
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

int gpioWrite(unsigned gpio, unsigned lv)
{
    if (gpio > 40) return -1;
    int was = atomic_exchange(&level[gpio], (int)(lv != 0));
    if (gpio == STEP && lv && !was && !atomic_load(&level[EN]))
        atomic_fetch_add(&microsteps_done, (atomic_load(&level[DIR]) ? -1 : 1) * (16 / microsteps()));
    return 0;
}

double jetgpio_mock_shaft_angle(void) { return atomic_load(&microsteps_done) * 2.0 * M_PI / (200.0 * 16); }
