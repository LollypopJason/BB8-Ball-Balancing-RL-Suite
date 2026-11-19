#pragma once
#include <cstdint>
extern double mock_shaft_rad;   // fake AS5600 angle source
struct MockWire {
  uint8_t reg = 0, buf[3]; int n = 0, i = 0;
  void begin() {}
  void setClock(long) {}
  void beginTransmission(int) {}
  void write(uint8_t r) { reg = r; }
  int endTransmission(bool = true) { return 0; }
  int requestFrom(int, int cnt) {
    double a = mock_shaft_rad / (2 * 3.14159265358979);
    a -= (long)a; if (a < 0) a += 1;
    int raw = (int)(a * 4096) & 4095;
    if (reg == 0x0B) buf[0] = 0x20;                       // magnet detected
    else { buf[0] = raw >> 8; buf[1] = raw & 0xFF; }
    n = cnt; i = 0; return cnt;
  }
  int read() { return buf[i++]; }
};
extern MockWire Wire;
