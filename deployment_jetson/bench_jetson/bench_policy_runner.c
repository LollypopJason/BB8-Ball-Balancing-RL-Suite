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
} S = {38, 40, 7, 36, 37, 35, 1, "run", "policy", "", "", 30.0, 0.0, 1};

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

/* ------------------------------------------------------------------ AS5600 over I2C */
static int i2c_fd = -1;

#ifdef BENCH_SIM
double jetgpio_mock_shaft_angle(void);                     /* host test: the mock simulates the magnet */
static int as5600_read(int *raw, int *magnet)
{
    double a = fmod(jetgpio_mock_shaft_angle(), TWO_PI);
    *raw = (int)((a < 0 ? a + TWO_PI : a) / TWO_PI * 4096) & 4095;
    *magnet = 1;
    return 0;
}
static int as5600_open(void) { return 0; }
#else
static int as5600_read(int *raw, int *magnet)
{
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
           "  --mode run|test-encoder|test-motor   (default run)\n"
           "  --controller policy|ramp   trained network (default) or the hand-written controller\n"
           "  --seconds S    run time (default 30)\n"
           "  --targets a,b  fixed targets: turns (position task) or rad/s (speed task); default random\n"
           "  --hold S       seconds per target (default random %.1f-%.1f s, like in training)\n"
           "  --log FILE     CSV log (import it in the app: Stepper Bench -> Import real log)\n"
           "  --seed N       random targets\n"
           "  pins (defaults = TMC2208_Driver.h): --step 38 --dir 40 --en 7 --ms1 36 --ms2 37\n"
           "  --as5600-dir 35 (-1 = not connected)   --i2c-bus 1 (pins 3/5)\n"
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
        {"i2c-bus", 1, 0, 'b'}, {"help", 0, 0, 'h'}, {0, 0, 0, 0}};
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
        fprintf(stderr, "AS5600 not answering on I2C bus %d (pins 3/5). Check 3.3 V, GND, SDA, SCL; "
                        "'sudo i2cdetect -y -r %d' must show 36.\n", S.i2c_bus, S.i2c_bus);
        goto end;
    }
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
    long n = 0;
    long long next = now_ns();
    while (g_run && t < S.seconds) {
        next += (long long)(1e9 * DT);
        sleep_until(next);
        if (shaft_update(&sh, sign) != 0) {
            fprintf(stderr, "lost the AS5600 - stopping\n");
            break;
        }
        t += DT;
        if (t >= g.t_next) goal_next(&g, t);
        float o[BENCH_POLICY_N_OBS];
        observe(&g, &sh, t, cmd, o);
        cmd = use_ramp ? ramp(o, cmd) : bench_policy_command(bench_policy_forward(o), (float)cmd);
        set_speed(cmd);
        double goal = BENCH_POLICY_TASK_SPEED ? g.ref : g.target;
        double err = BENCH_POLICY_TASK_SPEED ? g.ref - sh.vel : (g.target - sh.pos) * 180.0 / M_PI;
        sq += err * err;
        n++;
        /* safety: stalled (should turn, but does not) or far away from the target */
        stall = (fabs(cmd) > 3.0 && sh.vel * cmd < 0.25 * cmd * cmd) ? stall + DT : 0.0;
        if (stall > 0.3) {
            fprintf(stderr, "STALL at %.1f s (command %.1f rad/s, shaft %.1f rad/s) - stopping\n", t, cmd, sh.vel);
            break;
        }
        if (!BENCH_POLICY_TASK_SPEED && fabs(g.target - sh.pos) > BENCH_POLICY_ERR_CLIP_RAD) {
            fprintf(stderr, "run-away (%.1f turns from the target) - stopping\n", (g.target - sh.pos) / TWO_PI);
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
    ok = 1;
end:
    if (motor) motor_stop();
    if (log) fclose(log);
    if (i2c_fd >= 0) close(i2c_fd);
    gpioTerminate();
    return ok ? 0 : 1;
}
