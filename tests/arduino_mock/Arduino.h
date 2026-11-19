// Minimal host-side mock of the Arduino API - lets tests compile & run the bench sketch with g++.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#define F(x) x
#define PI 3.1415926535897932384626433832795
#define HIGH 1
#define LOW 0
#define OUTPUT 1
template <class A, class B> auto min(A a, B b) -> decltype(a < b ? a : b) { return a < b ? a : b; }
template <class A, class B> auto max(A a, B b) -> decltype(a > b ? a : b) { return a > b ? a : b; }
extern uint32_t mock_micros;
extern long mock_tone_hz;   // 0 = off
extern int mock_pins[32];
inline uint32_t micros() { return mock_micros; }
inline void pinMode(int, int) {}
inline void digitalWrite(int p, int v) { mock_pins[p] = v; }
inline void tone(int, unsigned int f) { mock_tone_hz = f; }
inline void noTone(int) { mock_tone_hz = 0; }
struct MockSerial {
  std::string in, out;
  void begin(long) {}
  int available() { return (int)in.size(); }
  int read() { int c = in[0]; in.erase(0, 1); return c; }
  void print(const char* s) { out += s; }
  void print(char c) { out += c; }
  void print(long v) { out += std::to_string(v); }
  void print(int v) { out += std::to_string(v); }
  void print(unsigned long v) { out += std::to_string(v); }
  template <class T> void println(T v) { print(v); out += "\n"; }
};
extern MockSerial Serial;
