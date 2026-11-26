# Jetson Nano: needs JETGPIO (https://github.com/Rubberazer/JETGPIO) installed (jetgpio.h + libjetgpio.so).
CC      ?= gcc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra
LDLIBS  = -ljetgpio -lpthread -lm

bench_policy_runner: bench_policy_runner.c bench_policy.c bench_policy.h
	$(CC) $(CFLAGS) -o $@ bench_policy_runner.c bench_policy.c $(LDLIBS)

clean:
	rm -f bench_policy_runner
