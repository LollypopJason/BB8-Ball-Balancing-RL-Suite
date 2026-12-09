/*
 * bench_policy_runner.c - the trained stepper-bench network on the Jetson Nano
 * =============================================================================
 *
 * One program for the single-motor bench (TMC2208 + JK42HS40 + AS5600), 100 times per second:
 *
 *   AS5600 angle (I2C) -> position + speed -> trained network (bench_policy.c) -> speed command
 *   -> step pulses (own thread) -> TMC2208 -> motor -> magnet -> AS5600 ...
 *
 *   make
 *   sudo ./bench_policy_runner --mode test-encoder     turn the shaft by hand: is the angle right?
 *   sudo ./bench_policy_runner --mode test-motor       direction + microsteps check
 *   sudo ./bench_policy_runner                         the trained network, 30 s, random targets
 *
 * Wiring (= TMC2208_Driver.h): STEP 38, DIR 40, EN 7, MS1 36, MS2 37; AS5600 SDA 3, SCL 5 (/dev/i2c-1),
 * AS5600 DIR 35 (held LOW). Ctrl-C stops the motor and switches the driver off. --help lists the options.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>
#include <linux/spi/spidev.h>

#include <jetgpio.h>
#include "bench_policy.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define TWO_PI (2.0 * M_PI)
#define HZ BENCH_POLICY_CONTROL_HZ
#define DT (1.0 / HZ)
#define MAX_STEP_RATE 32000.0            /* steps/s the pulse thread is asked for at most */

/* ------------------------------------------------------------------ settings (defaults = your wiring) */
static struct {
    int step, dir, en, ms1, ms2, as5600_dir, i2c_bus;
    char mode[16], controller[8], targets[256], log[256];
    double seconds, hold;
    unsigned seed;
    char encoder[8], spi_dev[32], adc[8];   /* encoder "i2c" | "analog" (AS5600 OUT -> MCP3208/MCP3008 on SPI) */
    int adc_ch;
    double max_speed, max_accel;            /* optional caps on the command [rad/s], [rad/s^2]; 0 = off */
} S = {38, 40, 7, 36, 37, 35, 1, "run", "policy", "", "", 30.0, 0.0, 1, "i2c", "/dev/spidev0.0", "mcp3208", 0,
       0.0, 0.0};

static int analog(void) { return !strcmp(S.encoder, "analog"); }
static int adc_bits(void) { return !strcmp(S.adc, "mcp3008") ? 10 : 12; }

static volatile sig_atomic_t g_run = 1;
static void on_signal(int s) { (void)s; g_run = 0; }

static long long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void sleep_until(long long t)
{
    struct timespec ts = {t / 1000000000LL, t % 1000000000LL};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR && g_run) {
    }
}

static void realtime(int prio, int cpu)
{
    struct sched_param sp = {.sched_priority = prio};
    sched_setscheduler(0, SCHED_FIFO, &sp);                 /* works with sudo; harmless otherwise */
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof set, &set);
    }
}

/* ------------------------------------------------------------------ motor */
/* Step pulses come from their own thread on the last CPU core: it adds (step rate x elapsed time) to a phase
 * and gives one STEP pulse per whole step - smooth at any speed, unlike usleep() loops. */
static atomic_long g_rate_mhz;          /* signed step rate [milli-steps/s], written by the control loop */
static atomic_int g_motor_on;
static atomic_long g_steps_out;         /* microsteps actually sent (signed): what the shaft should have turned */
static pthread_t g_thread;
static const double kStepsPerRad = 200.0 * BENCH_POLICY_MICROSTEPS / TWO_PI;

static void *step_thread(void *arg)
{
    (void)arg;
    realtime(80, (int)sysconf(_SC_NPROCESSORS_ONLN) - 1);
    long long prev = now_ns();
    double phase = 0.0;
    int high = 0, dir = 1, settle = 0;
    while (atomic_load(&g_motor_on)) {
        long long t = now_ns();
        double dt = (t - prev) * 1e-9;
        prev = t;
        if (dt > 5e-3) dt = 5e-3;
        double rate = atomic_load(&g_rate_mhz) / 1000.0;
        if (rate != 0.0 && (rate > 0) != (dir > 0)) {        /* new direction: DIR first, then a pause */
            dir = rate > 0 ? 1 : -1;
            gpioWrite((unsigned)S.dir, dir > 0 ? 0 : 1);
            settle = 3;
            phase = 0.0;
        }
        if (settle > 0) settle--;
        else phase += fabs(rate) * dt;
        if (phase > 4.0) phase = 4.0;                      /* after a hiccup catch up at most 4 steps */
        if (high) {
            gpioWrite((unsigned)S.step, 0);
            high = 0;
        } else if (settle == 0 && phase >= 1.0) {
            phase -= 1.0;
            gpioWrite((unsigned)S.step, 1);                /* the TMC2208 steps on the rising edge */
            atomic_fetch_add(&g_steps_out, dir);
            high = 1;
        }
        while (now_ns() - t < 2000) {                      /* 2 us per pass */
        }
    }
    gpioWrite((unsigned)S.step, 0);
    return NULL;
}

static void set_speed(double rads)
{
    double r = rads * kStepsPerRad;
    if (r > MAX_STEP_RATE) r = MAX_STEP_RATE;
    if (r < -MAX_STEP_RATE) r = -MAX_STEP_RATE;
    atomic_store(&g_rate_mhz, (long)llround(r * 1000.0));
}

static int motor_start(void)
{
    /* TMC2208 standalone microsteps: MS2 MS1 = 00 -> 8, 01 -> 2, 10 -> 4, 11 -> 16 */
    int ms = BENCH_POLICY_MICROSTEPS;
    int ms1 = (ms == 2 || ms == 16), ms2 = (ms == 4 || ms == 16);
    if (ms != 2 && ms != 4 && ms != 8 && ms != 16) {
        fprintf(stderr, "the policy was trained for %d microsteps; the TMC2208 pins only allow 2/4/8/16\n", ms);
        return -1;
    }
    int pins[5] = {S.step, S.dir, S.en, S.ms1, S.ms2};
    for (int i = 0; i < 5; ++i)
        if (gpioSetMode((unsigned)pins[i], JET_OUTPUT) < 0) {
            fprintf(stderr, "cannot use pin %d as output\n", pins[i]);
            return -1;
        }
    gpioWrite((unsigned)S.step, 0);
    gpioWrite((unsigned)S.ms1, (unsigned)ms1);
    gpioWrite((unsigned)S.ms2, (unsigned)ms2);
    gpioWrite((unsigned)S.en, 0);                          /* EN is active LOW: motor on */
    usleep(2000);
    atomic_store(&g_motor_on, 1);
    if (pthread_create(&g_thread, NULL, step_thread, NULL) != 0) {
        gpioWrite((unsigned)S.en, 1);
        return -1;
    }
    return 0;
}

static void motor_stop(void)
{
    set_speed(0.0);
    usleep(30000);
    if (atomic_exchange(&g_motor_on, 0)) pthread_join(g_thread, NULL);
    gpioWrite((unsigned)S.en, 1);                          /* driver off */
}

/* ------------------------------------------------------------------ AS5600 over I2C, or its analog OUT pin via
 * an SPI ADC (the Jetson has no analog inputs). Raw values are always reported in AS5600 12-bit units. */
static int i2c_fd = -1;

#ifdef BENCH_SIM
double jetgpio_mock_shaft_angle(void);                     /* host test: the mock simulates the magnet */
static int as5600_read(int *raw, int *magnet)
{
    double a = fmod(jetgpio_mock_shaft_angle(), TWO_PI);
    a = a < 0 ? a + TWO_PI : a;
    if (analog()) {                                        /* ADC resolution, scaled to 12-bit units */
        int n = 1 << adc_bits(), c = (int)(a / TWO_PI * n) & (n - 1);
        *raw = (c * 4096 / n) & 4095;
    } else {
        *raw = (int)(a / TWO_PI * 4096) & 4095;
    }
    *magnet = 1;
    return 0;
}
static int as5600_open(void) { return 0; }
#else
static int spi_fd = -1;

static int adc_convert(int ch, int *counts)                /* one single-ended conversion, SPI mode 0 */
{
    uint8_t tx[3], rx[3] = {0, 0, 0};
    if (adc_bits() == 10) { tx[0] = 0x01; tx[1] = (uint8_t)((0x08 | ch) << 4); tx[2] = 0; }
    else { tx[0] = (uint8_t)(0x06 | ((ch >> 2) & 1)); tx[1] = (uint8_t)((ch & 3) << 6); tx[2] = 0; }
    struct spi_ioc_transfer t;
    memset(&t, 0, sizeof t);
    t.tx_buf = (unsigned long)tx;
    t.rx_buf = (unsigned long)rx;
    t.len = 3;
    t.speed_hz = 1000000;
    t.bits_per_word = 8;
    if (ioctl(spi_fd, SPI_IOC_MESSAGE(1), &t) < 1) return -1;
    *counts = adc_bits() == 10 ? (((rx[1] & 0x03) << 8) | rx[2]) : (((rx[1] & 0x0F) << 8) | rx[2]);
    return 0;
}

static int analog_read(int *raw, int *magnet)
{
    int v[3], t;                                           /* median of 3: drops a sample caught at the */
    for (int k = 0; k < 3; ++k)                            /* 360 -> 0 deg jump of the analog output     */
        if (adc_convert(S.adc_ch, &v[k]) != 0) return -1;
    if (v[0] > v[1]) { t = v[0]; v[0] = v[1]; v[1] = t; }
    if (v[1] > v[2]) { t = v[1]; v[1] = v[2]; v[2] = t; }
    if (v[0] > v[1]) { t = v[0]; v[0] = v[1]; v[1] = t; }
    *raw = (int)((long)v[1] * 4096 / (1 << adc_bits())) & 4095;
    *magnet = 1;                                           /* the analog pin has no magnet status */
    return 0;
}

static int as5600_read(int *raw, int *magnet)
{
    if (analog()) return analog_read(raw, magnet);
    uint8_t reg = 0x0B, b[3];                              /* STATUS, RAW ANGLE high, low */
    struct i2c_msg m[2] = {{0x36, 0, 1, &reg}, {0x36, I2C_M_RD, 3, b}};
    struct i2c_rdwr_ioctl_data d = {m, 2};
    if (ioctl(i2c_fd, I2C_RDWR, &d) != 2) return -1;
    *raw = ((b[1] & 0x0F) << 8) | b[2];
    *magnet = (b[0] & 0x20) ? ((b[0] & 0x10) ? 2 : ((b[0] & 0x08) ? 3 : 1)) : 0;
    return 0;
}

static int as5600_open(void)
{
    if (analog()) {
        uint8_t mode = SPI_MODE_0;
        uint32_t hz = 1000000;
        if ((spi_fd = open(S.spi_dev, O_RDWR)) < 0) {
            fprintf(stderr, "cannot open %s (%s) - enable SPI1 with jetson-io (pins 19/21/23/24)\n", S.spi_dev,
                    strerror(errno));
            return -1;
        }
        ioctl(spi_fd, SPI_IOC_WR_MODE, &mode);
        ioctl(spi_fd, SPI_IOC_WR_MAX_SPEED_HZ, &hz);
        return 0;
    }
    char dev[24];
    snprintf(dev, sizeof dev, "/dev/i2c-%d", S.i2c_bus);
    if ((i2c_fd = open(dev, O_RDWR)) < 0) {
        fprintf(stderr, "cannot open %s (%s)\n", dev, strerror(errno));
        return -1;
    }
    return 0;
}
#endif

static const char *magnet_text(int m)
{
    return m == 1 ? "ok" : m == 0 ? "NOT FOUND" : m == 2 ? "too weak (too far)" : "too strong (too close)";
}

typedef struct { int raw, magnet, have, fails; double prev, pos, vel; } shaft_t;

/* Unwrapped position [rad] since the start and the same speed filter as in training. */
static int shaft_update(shaft_t *s, int sign)
{
    int raw, mag;
    if (as5600_read(&raw, &mag) != 0) return ++s->fails > 5 ? -1 : 0;   /* a few missed reads are fine */
    s->fails = 0;
    s->raw = raw;
    s->magnet = mag;
    double a = sign * raw * TWO_PI / 4096.0;
    if (s->have) {
        double d = remainder(a - s->prev, TWO_PI);
        s->pos += d;
        s->vel = BENCH_POLICY_ENC_LPF_ALPHA * d / DT + (1.0 - BENCH_POLICY_ENC_LPF_ALPHA) * s->vel;
    }
    s->prev = a;
    s->have = 1;
    return 0;
}

/* Run at `rads` for `secs` (then stop), tracking the shaft; returns how far it turned [rad]. */
static double spin(double rads, double secs, shaft_t *s, int sign)
{
    double start = s->pos;
    long long next = now_ns();
    for (int k = 0; k < (int)((secs + 0.2) * HZ) && g_run; ++k) {
        set_speed(k < (int)(secs * HZ) ? rads : 0.0);
        next += (long long)(1e9 * DT);
        sleep_until(next);
        shaft_update(s, sign);
    }
    return s->pos - start;
}

/* Ramp to `top` [rad/s] with `accel` [rad/s^2], hold, ramp down; then the same backwards. Returns how far the
 * shaft fell behind (or ran ahead of) the step pulses [rad]: a stepper that loses synchronisation misses steps. */
static double limits_move(double top, double accel, shaft_t *s, int sign)
{
    double worst = 0.0;
    for (int d = 1; d >= -1 && g_run; d -= 2) {
        long out0 = atomic_load(&g_steps_out);
        double pos0 = s->pos, v = 0.0, t_hold = 0.3;
        int phase = 0;                                     /* 0 up, 1 hold, 2 down, 3 settle */
        long long next = now_ns();
        for (int k = 0; k < 6 * HZ && g_run && phase < 4; ++k) {
            if (phase == 0 && (v += accel * DT) >= top) { v = top; phase = 1; }
            else if (phase == 1 && (t_hold -= DT) <= 0) phase = 2;
            else if (phase == 2 && (v -= accel * DT) <= 0) { v = 0; phase = 3; t_hold = 0.15; }
            else if (phase == 3 && (t_hold -= DT) <= 0) phase = 4;
            set_speed(d * v);                              /* positive command = positive shaft position */
            next += (long long)(1e9 * DT);
            sleep_until(next);
            if (shaft_update(s, sign) != 0) return 1e9;
        }
        double sent = (atomic_load(&g_steps_out) - out0) / kStepsPerRad;
        double slip = fabs((s->pos - pos0) - sent);
        if (slip > worst) worst = slip;
    }
    return worst;
}

/* --mode test-limits: which top speeds and accelerations this motor + driver + load follows without losing steps.
 * Prints the training settings (Bench tab) and runner caps that keep the network inside them. */
static void test_limits(shaft_t *s, int sign)
{
    const double speeds[] = {10, 20, 30, 40, 50, 60}, accels[] = {250, 500, 1000, 2000, 4000};
    const double tol = 4.0 * TWO_PI / 200.0;               /* 4 full steps behind = lost synchronisation */
    double best_speed = 0.0, min_ok_accel = 1e9;
    printf("speed [rad/s] | highest acceleration it followed [rad/s^2]\n");
    for (int i = 0; i < 6 && g_run; ++i) {
        double ok_acc = 0.0;
        for (int j = 0; j < 5 && g_run; ++j) {
            double slip = limits_move(speeds[i], accels[j], s, sign);
            if (slip > tol) {
                set_speed(0.0);
                usleep(300000);
                shaft_update(s, sign);
                break;
            }
            ok_acc = accels[j];
        }
        if (ok_acc > 0) printf("%13.0f | %.0f\n", speeds[i], ok_acc);
        else printf("%13.0f | none (loses steps even at 250 rad/s^2)\n", speeds[i]);
        if (ok_acc <= 0) break;
        best_speed = speeds[i];
        if (ok_acc < min_ok_accel) min_ok_accel = ok_acc;
    }
    set_speed(0.0);
    if (best_speed <= 0) {
        printf("The motor does not follow even 10 rad/s at 250 rad/s^2: check the supply (12-24 V), the TMC2208 "
               "current (Vref) and that nothing blocks the shaft.\n");
        return;
    }
    double sp = 0.8 * best_speed, acc = 0.6 * min_ok_accel;   /* keep a margin */
    printf("\nSafe: up to %.0f rad/s at up to %.0f rad/s^2 (80 %% / 60 %% of what worked).\n", sp, acc);
    printf("Use it now (the network is limited, no retraining):\n"
           "  sudo ./bench_policy_runner --max-speed %.0f --max-accel %.0f\n", sp, acc);
    printf("Better: retrain in the app (Bench tab -> Train this bench) with\n"
           "  Max speed %.0f rad/s, Max acceleration %.0f rad/s^2\n", sp, acc);
}

/* ------------------------------------------------------------------ goals (like in training) */
typedef struct { double t_next, target, ref, next_ref, list[64]; int n, i; uint32_t rng; } goals_t;

static double urand(goals_t *g, double lo, double hi)
{
    g->rng ^= g->rng << 13;
    g->rng ^= g->rng >> 17;
    g->rng ^= g->rng << 5;
    return lo + (hi - lo) * (g->rng / 4294967296.0);
}

static double next_value(goals_t *g)
{
    if (g->n) return BENCH_POLICY_TASK_SPEED ? g->list[g->i++ % g->n] : g->list[g->i++ % g->n] * TWO_PI;
    if (BENCH_POLICY_TASK_SPEED)
        return urand(g, 0, 1) < 0.2 ? 0.0 : urand(g, -BENCH_POLICY_SPEED_REF_MAX, BENCH_POLICY_SPEED_REF_MAX);
    return urand(g, -BENCH_POLICY_TARGET_TURNS, BENCH_POLICY_TARGET_TURNS) * TWO_PI;
}

static void goal_next(goals_t *g, double t)
{
    g->t_next = t + (S.hold > 0 ? S.hold : urand(g, BENCH_POLICY_HOLD_MIN_S, BENCH_POLICY_HOLD_MAX_S));
    if (BENCH_POLICY_TASK_SPEED) {
        g->ref = g->next_ref;
        g->next_ref = next_value(g);
    } else {
        g->target = next_value(g);
    }
}

static void goals_init(goals_t *g)
{
    memset(g, 0, sizeof *g);
    g->rng = S.seed ? S.seed : 1;
    for (char *p = S.targets, *e; *p && g->n < 64; p = (*e == ',') ? e + 1 : e) {
        g->list[g->n] = strtod(p, &e);
        if (e == p) break;
        g->n++;
    }
    if (BENCH_POLICY_TASK_SPEED) g->next_ref = next_value(g);
    goal_next(g, 0.0);
}

/* The network's inputs, exactly as in training (bench_rl_env.GoalSchedule.observe). */
static void observe(const goals_t *g, const shaft_t *s, double t, double cmd, float *o)
{
#if BENCH_POLICY_TASK_SPEED
    o[0] = (float)g->ref;
    o[1] = (float)(t + BENCH_POLICY_PREVIEW_S < g->t_next ? g->ref : g->next_ref);
    o[2] = (float)s->vel;
    o[3] = (float)cmd;
#else
    (void)t;
    o[0] = (float)fmax(-BENCH_POLICY_ERR_CLIP_RAD, fmin(BENCH_POLICY_ERR_CLIP_RAD, g->target - s->pos));
    o[1] = (float)s->vel;
    o[2] = (float)cmd;
#endif
}

/* Hand-written comparison controller (= RampController in the app): limited speed and acceleration. */
static double ramp(const float *o, double prev)
{
    const double acc = 300.0, step = acc * DT;
#if BENCH_POLICY_TASK_SPEED
    double want = o[1];
#else
    double want = fmax(-40.0, fmin(40.0, 6.0 * o[0]));
    double brake = sqrt(2.0 * acc * 0.8 * fabs(o[0]));     /* slow down in time */
    if (fabs(want) > brake) want = copysign(brake, o[0]);
#endif
    return prev + fmax(-step, fmin(step, want - prev));
}

/* ------------------------------------------------------------------ main */
static void usage(void)
{
    printf("sudo ./bench_policy_runner [options]\n"
           "  --mode run|test-encoder|test-motor|test-limits   (default run)\n"
           "         test-limits: the top speed / acceleration your motor follows without losing steps\n"
           "  --max-speed R  --max-accel A   cap the command at R rad/s and A rad/s^2 (default: no cap)\n"
           "  --controller policy|ramp   trained network (default) or the hand-written controller\n"
           "  --seconds S    run time (default 30)\n"
           "  --targets a,b  fixed targets: turns (position task) or rad/s (speed task); default random\n"
           "  --hold S       seconds per target (default random %.1f-%.1f s, like in training)\n"
           "  --log FILE     CSV log (import it in the app: Stepper Bench -> Import real log)\n"
           "  --seed N       random targets\n"
           "  pins (defaults = TMC2208_Driver.h): --step 38 --dir 40 --en 7 --ms1 36 --ms2 37\n"
           "  --as5600-dir 35 (-1 = not connected)   --i2c-bus 1 (pins 3/5)\n"
           "  --encoder i2c|analog   analog = AS5600 OUT pin into an SPI ADC (no I2C bus needed):\n"
           "  --spi-dev /dev/spidev0.0 --adc mcp3208|mcp3008 --adc-ch 0\n"
           "This network: %s task, trained for %d microsteps (set via MS1/MS2 automatically).\n",
           (double)BENCH_POLICY_HOLD_MIN_S, (double)BENCH_POLICY_HOLD_MAX_S,
           BENCH_POLICY_TASK_SPEED ? "speed" : "position", BENCH_POLICY_MICROSTEPS);
}

static void parse(int argc, char **argv)
{
    static struct option o[] = {
        {"mode", 1, 0, 'M'}, {"controller", 1, 0, 'C'}, {"seconds", 1, 0, 't'}, {"targets", 1, 0, 'G'},
        {"hold", 1, 0, 'H'}, {"log", 1, 0, 'L'}, {"seed", 1, 0, 'S'}, {"step", 1, 0, 's'}, {"dir", 1, 0, 'd'},
        {"en", 1, 0, 'e'}, {"ms1", 1, 0, '1'}, {"ms2", 1, 0, '2'}, {"as5600-dir", 1, 0, 'a'},
        {"i2c-bus", 1, 0, 'b'}, {"encoder", 1, 0, 'E'}, {"spi-dev", 1, 0, 'P'}, {"adc", 1, 0, 'A'},
        {"adc-ch", 1, 0, 'c'}, {"max-speed", 1, 0, 'V'}, {"max-accel", 1, 0, 'X'}, {"help", 0, 0, 'h'},
        {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "h", o, NULL)) != -1;) {
        switch (c) {
        case 'M': snprintf(S.mode, sizeof S.mode, "%s", optarg); break;
        case 'C': snprintf(S.controller, sizeof S.controller, "%s", optarg); break;
        case 't': S.seconds = atof(optarg); break;
        case 'G': snprintf(S.targets, sizeof S.targets, "%s", optarg); break;
        case 'H': S.hold = atof(optarg); break;
        case 'L': snprintf(S.log, sizeof S.log, "%s", optarg); break;
        case 'S': S.seed = (unsigned)strtoul(optarg, NULL, 0); break;
        case 's': S.step = atoi(optarg); break;
        case 'd': S.dir = atoi(optarg); break;
        case 'e': S.en = atoi(optarg); break;
        case '1': S.ms1 = atoi(optarg); break;
        case '2': S.ms2 = atoi(optarg); break;
        case 'a': S.as5600_dir = atoi(optarg); break;
        case 'b': S.i2c_bus = atoi(optarg); break;
        case 'E': snprintf(S.encoder, sizeof S.encoder, "%s", optarg); break;
        case 'P': snprintf(S.spi_dev, sizeof S.spi_dev, "%s", optarg); break;
        case 'A': snprintf(S.adc, sizeof S.adc, "%s", optarg); break;
        case 'c': S.adc_ch = atoi(optarg); break;
        case 'V': S.max_speed = atof(optarg); break;
        case 'X': S.max_accel = atof(optarg); break;
        default: usage(); exit(c == 'h' ? 0 : 2);
        }
    }
}

int main(int argc, char **argv)
{
    parse(argc, argv);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (gpioInitialise() < 0) {
        fprintf(stderr, "JETGPIO could not start - run with sudo\n");
        return 1;
    }
    int ok = 0, motor = 0;
    FILE *log = NULL;
    shaft_t sh = {0};
    if (S.as5600_dir >= 0 && gpioSetMode((unsigned)S.as5600_dir, JET_OUTPUT) == 0)
        gpioWrite((unsigned)S.as5600_dir, 0);              /* fixed counting direction (never floating) */
    if (as5600_open() != 0 || shaft_update(&sh, 1) != 0 || !sh.have) {
        if (analog())
            fprintf(stderr, "no reading from the %s on %s (channel %d). Check its 3.3 V, GND, CS/SCK/MOSI/MISO "
                            "and the AS5600 OUT -> CH%d wire.\n", S.adc, S.spi_dev, S.adc_ch, S.adc_ch);
        else
            fprintf(stderr, "AS5600 not answering on I2C bus %d (pins 3/5). Check 3.3 V, GND, SDA, SCL; "
                            "'sudo i2cdetect -y -r %d' must show 36.\n", S.i2c_bus, S.i2c_bus);
        goto end;
    }
    if (analog())
        printf("AS5600 analog via %s channel %d (%d bit; no magnet status in analog mode - check the angle "
               "with --mode test-encoder)\n", S.adc, S.adc_ch, adc_bits());
    else
        printf("AS5600 found, magnet %s\n", magnet_text(sh.magnet));

    if (!strcmp(S.mode, "test-encoder")) {                 /* motor stays off: turn the shaft by hand */
        printf("Turn the shaft by hand (Ctrl-C to stop).\n");
        long long next = now_ns();
        for (int k = 0; g_run && k < (int)(S.seconds * HZ); ++k) {
            next += (long long)(1e9 * DT);
            sleep_until(next);
            if (shaft_update(&sh, 1) != 0) {
                fprintf(stderr, "lost the AS5600\n");
                goto end;
            }
            if (k % 10 == 0)
                printf("angle %6.1f deg   turns %+8.3f   speed %+6.1f rad/s   magnet %s\n",
                       sh.raw * 360.0 / 4096, sh.pos / TWO_PI, sh.vel, magnet_text(sh.magnet));
        }
        ok = 1;
        goto end;
    }

    if (motor_start() != 0) goto end;
    motor = 1;
    realtime(70, -1);
    /* which way does the encoder count when the motor turns "forward"? */
    double moved = spin(3.0, 0.4, &sh, 1);
    if (fabs(moved) < 0.2) {
        fprintf(stderr, "the motor did not turn the encoder (%.2f rad). Check motor power (12-24 V), STEP/DIR/EN "
                        "wires and the magnet.\n", moved);
        goto end;
    }
    int sign = moved > 0 ? 1 : -1;

    if (!strcmp(S.mode, "test-motor")) {
        const double v[4] = {5, -5, 15, -15};
        for (int i = 0; i < 4 && g_run; ++i) {
            double m = sign * spin(v[i], 1.0, &sh, 1);
            printf("%+5.1f rad/s for 1 s: shaft turned %+6.2f rad (expected %+6.2f) -> ratio %.2f\n", v[i], m, v[i],
                   m / v[i]);
        }
        printf("ratio ~1.00 = OK.  ~2 or ~0.5: microsteps differ - are MS1/MS2 on pins %d/%d?\n", S.ms1, S.ms2);
        ok = 1;
        goto end;
    }

    if (!strcmp(S.mode, "test-limits")) {
        printf("Measuring the motor limits (about 1 minute, the shaft turns both ways; Ctrl-C stops).\n");
        test_limits(&sh, sign);
        ok = 1;
        goto end;
    }

    /* ---- the trained network (or the ramp controller) */
    int use_ramp = !strcmp(S.controller, "ramp");
    if (S.log[0] && (log = fopen(S.log, "w")))
        fprintf(log, "t_s,cmd_rads,step_hz,enc_raw,magnet,goal,enc_pos_rad,enc_vel_rads\n");
    printf("%s, %s task, %.0f s (Ctrl-C to stop)\n", use_ramp ? "ramp controller" : "trained network",
           BENCH_POLICY_TASK_SPEED ? "speed" : "position", S.seconds);
    goals_t g;
    goals_init(&g);
    memset(&sh, 0, sizeof sh);                             /* positions count from here, like in training */
    shaft_update(&sh, sign);
    double cmd = 0.0, t = 0.0, stall = 0.0, sq = 0.0;
    int fault = 0;                                         /* stopped by a safety check -> exit code 1 */
    long n = 0;
    long long next = now_ns();
    while (g_run && t < S.seconds) {
        next += (long long)(1e9 * DT);
        sleep_until(next);
        if (shaft_update(&sh, sign) != 0) {
            fprintf(stderr, "lost the AS5600 - stopping\n");
            fault = 1;
            break;
        }
        t += DT;
        if (t >= g.t_next) goal_next(&g, t);
        float o[BENCH_POLICY_N_OBS];
        observe(&g, &sh, t, cmd, o);
        double want = use_ramp ? ramp(o, cmd) : bench_policy_command(bench_policy_forward(o), (float)cmd);
        if (S.max_accel > 0)                               /* optional caps; the network sees the capped command */
            want = cmd + fmax(-S.max_accel * DT, fmin(S.max_accel * DT, want - cmd));
        if (S.max_speed > 0) want = fmax(-S.max_speed, fmin(S.max_speed, want));
        cmd = want;
        set_speed(cmd);
        double goal = BENCH_POLICY_TASK_SPEED ? g.ref : g.target;
        double err = BENCH_POLICY_TASK_SPEED ? g.ref - sh.vel : (g.target - sh.pos) * 180.0 / M_PI;
        sq += err * err;
        n++;
        /* safety: stalled (should turn, but does not) or far away from the target */
        stall = (fabs(cmd) > 3.0 && sh.vel * cmd < 0.25 * cmd * cmd) ? stall + DT : 0.0;
        if (stall > 0.3) {
            fprintf(stderr, "STALL at %.1f s (command %.1f rad/s, shaft %.1f rad/s) - stopping\n", t, cmd, sh.vel);
            fault = 1;
            break;
        }
        if (!BENCH_POLICY_TASK_SPEED && fabs(g.target - sh.pos) > BENCH_POLICY_ERR_CLIP_RAD) {
            fprintf(stderr, "run-away (%.1f turns from the target) - stopping\n", (g.target - sh.pos) / TWO_PI);
            fault = 1;
            break;
        }
        if (log)
            fprintf(log, "%.3f,%.4f,%.1f,%d,%d,%.4f,%.4f,%.3f\n", t, cmd, cmd * kStepsPerRad, sh.raw, sh.magnet,
                    goal, sh.pos, sh.vel);
        if (n % HZ == 0) {
            if (BENCH_POLICY_TASK_SPEED)
                printf("t=%4.0fs  target %+6.1f rad/s  shaft %+6.1f rad/s\n", t, goal, sh.vel);
            else
                printf("t=%4.0fs  target %+6.2f turns  shaft %+6.2f turns\n", t, goal / TWO_PI, sh.pos / TWO_PI);
        }
    }
    printf("finished after %.1f s, error %.1f %s rms\n", t, n ? sqrt(sq / n) : 0.0,
           BENCH_POLICY_TASK_SPEED ? "rad/s" : "deg");
    ok = !fault;
end:
    if (motor) motor_stop();
    if (log) fclose(log);
    if (i2c_fd >= 0) close(i2c_fd);
#ifndef BENCH_SIM
    if (spi_fd >= 0) close(spi_fd);
#endif
    gpioTerminate();
    return ok ? 0 : 1;
}
