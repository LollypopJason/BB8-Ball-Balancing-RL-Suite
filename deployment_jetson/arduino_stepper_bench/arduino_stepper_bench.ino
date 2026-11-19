/*
 * BB-8 stepper bench - one JK42HS40 stepper + TMC2208 (STEP/DIR) + AS5600 magnetic encoder
 * ==========================================================================================
 * Runs the same test profiles as the simulator (stepper_bench.py: step, staircase, ramp, sine,
 * move) and streams 100 Hz samples to the PC over USB serial. The desktop app (model switcher ->
 * "Stepper Bench") connects to this sketch, runs a test on the real motor and overlays the
 * measurement on the simulation. Works on Arduino Uno / Nano (ATmega328P) and Nano 33 IoT (SAMD21).
 *
 * Wiring (Uno / Nano; Nano 33 IoT identical pin numbers, but 3.3 V logic -> VIO = 3.3 V):
 *   TMC2208  STEP  -> D2        DIR -> D3        EN -> D4 (LOW = motor powered)
 *            MS1   -> D5        MS2 -> D6        (the sketch selects the microsteps)
 *            VIO   -> 5 V (Uno/Nano) or 3.3 V (Nano 33 IoT)    GND -> GND
 *            VM    -> 12-24 V motor supply (+100 uF capacitor)  GND -> supply GND (common with Arduino)
 *            A1 A2 B1 B2 -> motor coils (JST cable from the motor)
 *   AS5600   VCC -> 5 V or 3.3 V (check your board)   GND -> GND   SDA -> A4   SCL -> A5   DIR -> GND
 *            (diametric magnet centred on the rear shaft, 0.5-3 mm gap)
 *
 * Serial protocol (115200 baud, one command per line):
 *   PING                          -> "PONG bb8-bench 1 <microsteps>"
 *   MS <2|4|8|16>                 -> select microsteps (TMC2208 standalone MS1/MS2 table)
 *   EN <0|1>                      -> disable / enable the driver
 *   RUN <profile> <amp> <dur> <freq> <revs>   profile = step|staircase|ramp|sine|move, amp in rad/s
 *   V <rad/s>                     -> manual constant speed (streams until STOP)
 *   STOP                          -> stop motion and streaming
 * Samples:  "D <t_ms> <cmd_mrad_s> <step_hz> <enc_raw 0..4095> <magnet>"   magnet: 1 ok, 0 none, 2 weak, 3 strong
 * End of a RUN: "END".  Info / warnings: "MSG <text>".
 */
#include <Arduino.h>
#include <Wire.h>
#include <math.h>

static const uint8_t PIN_STEP = 2, PIN_DIR = 3, PIN_EN = 4, PIN_MS1 = 5, PIN_MS2 = 6;
static const uint8_t AS5600_ADDR = 0x36;
static const float FULL_STEPS = 200.0f;
static const uint32_t TICK_US = 10000;          // 100 Hz, matches the simulator's control rate

static int microsteps = 16;
static float stepsPerRad = FULL_STEPS * 16 / (2.0f * PI);

// profile state
static char profileName[12] = "";
static float pAmp = 0, pDur = 0, pFreq = 1, pRevs = 5;
static bool running = false, manual = false;
static float manualSpeed = 0;
static uint32_t t0 = 0, nextTick = 0;
static long currentHz = 0;
// software stepping below tone()'s minimum frequency
static uint32_t lastToggle = 0, halfPeriodUs = 0;
static bool softStepping = false, stepLevel = false;

static void setMicrosteps(int ms) {
  // TMC2208 standalone: MS2 MS1 = 00 -> 8, 01 -> 2, 10 -> 4, 11 -> 16
  bool ms1 = (ms == 2 || ms == 16), ms2 = (ms == 4 || ms == 16);
  if (ms != 2 && ms != 4 && ms != 8 && ms != 16) { ms = 16; ms1 = ms2 = true; }
  digitalWrite(PIN_MS1, ms1 ? HIGH : LOW);
  digitalWrite(PIN_MS2, ms2 ? HIGH : LOW);
  microsteps = ms;
  stepsPerRad = FULL_STEPS * ms / (2.0f * PI);
}

// ---- identical to stepper_bench.profile_value() ----
static float profileValue(const char* name, float t, float amp, float dur, float freq, float revs) {
  if (!strcmp(name, "step")) {
    float seg = (dur - 1.5f) / 2.0f;
    if (seg < 0.1f) seg = 0.1f;
    if (t < 0.5f) return 0.0f;
    if (t < 0.5f + seg) return amp;
    if (t < 1.0f + seg) return 0.0f;
    return (t < 1.0f + 2.0f * seg) ? -amp : 0.0f;
  }
  if (!strcmp(name, "staircase")) {
    int k = (int)(t / (dur / 6.0f));
    return (k <= 0 || k >= 6) ? 0.0f : amp * k / 5.0f;
  }
  if (!strcmp(name, "ramp")) {
    float half = dur / 2.0f;
    if (t < half) return amp * t / half;
    float v = (dur - t) / half;
    return amp * (v > 0 ? v : 0);
  }
  if (!strcmp(name, "sine")) return amp * sinf(2.0f * PI * freq * t);
  if (!strcmp(name, "move")) return (t < revs * 2.0f * PI / max(fabsf(amp), 0.001f)) ? amp : 0.0f;
  return 0.0f;
}

static float profileDuration() {
  if (!strcmp(profileName, "move")) return pRevs * 2.0f * PI / max(fabsf(pAmp), 0.001f) + 1.0f;
  return pDur;
}

static void applyStepRate(long hz) {
  if (hz == currentHz) return;
  digitalWrite(PIN_DIR, hz >= 0 ? HIGH : LOW);
  long a = labs(hz);
  if (a == 0) {
    noTone(PIN_STEP);
    softStepping = false;
    digitalWrite(PIN_STEP, LOW);
  } else if (a < 31) {                       // tone() cannot go this low -> toggle in loop()
    noTone(PIN_STEP);
    softStepping = true;
    halfPeriodUs = 500000UL / (uint32_t)a;
  } else {
    softStepping = false;
    tone(PIN_STEP, (unsigned int)min(a, 65000L));
  }
  currentHz = hz;
}

static int readReg(uint8_t reg, uint8_t n, uint8_t* out) {
  Wire.beginTransmission(AS5600_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0;
  if (Wire.requestFrom((int)AS5600_ADDR, (int)n) != n) return 0;
  for (uint8_t i = 0; i < n; ++i) out[i] = Wire.read();
  return n;
}

static bool readEncoder(int& raw, int& magnet) {
  uint8_t st, a[2];
  if (!readReg(0x0B, 1, &st) || !readReg(0x0C, 2, a)) { raw = -1; magnet = 0; return false; }  // STATUS, RAW ANGLE
  raw = ((a[0] & 0x0F) << 8) | a[1];
  magnet = (st & 0x20) ? ((st & 0x10) ? 2 : ((st & 0x08) ? 3 : 1)) : 0;
  return true;
}

static void stopAll() {
  running = manual = false;
  applyStepRate(0);
}

static const char* DELIM = " \t\r\n";

static void handleLine(char* line) {
  char* cmd = strtok(line, DELIM);
  if (!cmd) return;
  if (!strcmp(cmd, "PING")) {
    Serial.print(F("PONG bb8-bench 1 "));
    Serial.println(microsteps);
  } else if (!strcmp(cmd, "MS")) {
    char* a = strtok(NULL, DELIM);
    if (a) setMicrosteps(atoi(a));
    Serial.print(F("MSG microsteps ")); Serial.println(microsteps);
  } else if (!strcmp(cmd, "EN")) {
    char* a = strtok(NULL, DELIM);
    digitalWrite(PIN_EN, (a && atoi(a)) ? LOW : HIGH);
  } else if (!strcmp(cmd, "RUN")) {
    char* n = strtok(NULL, DELIM);
    if (!n) return;
    strncpy(profileName, n, sizeof(profileName) - 1);
    char* a;
    pAmp = (a = strtok(NULL, DELIM)) ? atof(a) : 10.0f;
    pDur = (a = strtok(NULL, DELIM)) ? atof(a) : 6.0f;
    pFreq = (a = strtok(NULL, DELIM)) ? atof(a) : 1.0f;
    pRevs = (a = strtok(NULL, DELIM)) ? atof(a) : 5.0f;
    digitalWrite(PIN_EN, LOW);
    manual = false;
    running = true;
    t0 = micros();
    nextTick = t0;
  } else if (!strcmp(cmd, "V")) {
    char* a = strtok(NULL, DELIM);
    manualSpeed = a ? atof(a) : 0.0f;
    digitalWrite(PIN_EN, LOW);
    if (!manual) { t0 = micros(); nextTick = t0; }
    running = false;
    manual = true;
  } else if (!strcmp(cmd, "STOP")) {
    stopAll();
    Serial.println(F("END"));
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_STEP, OUTPUT); pinMode(PIN_DIR, OUTPUT); pinMode(PIN_EN, OUTPUT);
  pinMode(PIN_MS1, OUTPUT); pinMode(PIN_MS2, OUTPUT);
  digitalWrite(PIN_EN, LOW);                 // enabled: the motor holds position
  setMicrosteps(16);
  Wire.begin();
  Wire.setClock(400000);
  int raw, mag;
  if (!readEncoder(raw, mag)) Serial.println(F("MSG AS5600 not responding on I2C (check SDA/SCL/VCC)"));
  else if (mag != 1) Serial.println(F("MSG AS5600 magnet not detected / too weak / too strong"));
  Serial.println(F("MSG bb8-bench ready"));
}

void loop() {
  static char buf[64];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { buf[n] = 0; handleLine(buf); n = 0; }
    else if (n < sizeof(buf) - 1) buf[n++] = c;
  }
  uint32_t now = micros();
  if (softStepping && now - lastToggle >= halfPeriodUs) {
    lastToggle = now;
    stepLevel = !stepLevel;
    digitalWrite(PIN_STEP, stepLevel ? HIGH : LOW);
  }
  if (!(running || manual) || (int32_t)(now - nextTick) < 0) return;
  nextTick += TICK_US;
  float t = (now - t0) * 1e-6f;
  float cmd;
  if (running) {
    float tt = (float)((nextTick - TICK_US - t0) / 1000UL) * 1e-3f;   // exact 10 ms grid like the simulator
    if (tt >= profileDuration()) { stopAll(); Serial.println(F("END")); return; }
    cmd = profileValue(profileName, tt, pAmp, pDur, pFreq, pRevs);
    t = tt;
  } else {
    cmd = manualSpeed;
  }
  long hz = lroundf(cmd * stepsPerRad);
  applyStepRate(hz);
  int raw, mag;
  readEncoder(raw, mag);
  Serial.print('D'); Serial.print(' ');
  Serial.print((unsigned long)(t * 1000.0f + 0.5f)); Serial.print(' ');
  Serial.print(lroundf(cmd * 1000.0f)); Serial.print(' ');
  Serial.print(hz); Serial.print(' ');
  Serial.print(raw); Serial.print(' ');
  Serial.println(mag);
}
