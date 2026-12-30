# TreeSprint + m2cgen

This demo attaches TreeSprint to m2cgen. Python trains a Random Forest
sensor-fault classifier, m2cgen exports the model to native C, and the C
inference harness validates the generated code against Python predictions.

The deployed C binary does not need Python or m2cgen. The generated C code
uses only standard C and is suitable for cross-compilation to a Linux embedded
board.

## Run

Install the project dependencies:

    python3 -m pip install -r requirements.txt

From this directory:

    make

The Makefile:

- trains the model
- exports `build/model.c` with `m2cgen.export_to_c`
- writes test sensor rows and Python predictions
- compiles the C inference harness
- validates C predictions against Python

The synthetic data demonstrates the pipeline rather than real fault detection.

## Model

- Random Forest classifier
- 100 trees
- 6 sensor features
- binary output: `0 = normal`, `1 = fault`
- 50,000 training rows
- 100,000 test rows
