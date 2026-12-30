PYTHON ?= python3
CC ?= gcc
CFLAGS ?= -O3

.PHONY: all test clean

all: test

test: build/score
	./build/score

build/model.c: train.py
	$(PYTHON) train.py

build/score: score.c build/model.c
	mkdir -p build
	$(CC) $(CFLAGS) score.c build/model.c -o $@ -lm

clean:
	rm -rf build
