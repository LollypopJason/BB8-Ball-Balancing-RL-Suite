// Runs the bench sketch on the host: feeds serial commands, advances time in 100 us steps, integrates the
// step pulses (tone frequency + DIR pin) into a fake shaft angle read back through the mock AS5600.
#include "Arduino.h"
#include "Wire.h"
uint32_t mock_micros = 0; long mock_tone_hz = 0; int mock_pins[32] = {0}; double mock_shaft_rad = 0;
MockSerial Serial; MockWire Wire;
#include "../../deployment_jetson/arduino_stepper_bench/arduino_stepper_bench.ino"
int main(int argc, char** argv) {
  setup();
  Serial.in = std::string(argv[1]) + "\n";
  const double seconds = atof(argv[2]);
  for (uint32_t k = 0; k < (uint32_t)(seconds * 10000); ++k) {
    mock_micros += 100;
    double hz = mock_tone_hz ? (double)mock_tone_hz : 0.0;
    double dir = mock_pins[3] ? 1.0 : -1.0;
    mock_shaft_rad += dir * hz * 1e-4 / (200.0 * microsteps / (2 * PI));
    loop();
  }
  fputs(Serial.out.c_str(), stdout);
  return 0;
}
