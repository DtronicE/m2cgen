#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define ROWS 100000
#define FEATURES 6

void treesprint_score(double *input, double *output);

static int classify(const double *x) {
    double output[2];
    treesprint_score((double *)x, output);
    return output[1] > output[0];
}

int main(void) {
    static double X[ROWS][FEATURES];
    static unsigned char py[ROWS];
    unsigned char c[ROWS];
    FILE *a = fopen("build/test.bin", "rb");
    FILE *b = fopen("build/py_predictions.bin", "rb");
    if (!a || !b) {
        fprintf(stderr, "cannot open build/test.bin or build/py_predictions.bin\n");
        if (a) fclose(a);
        if (b) fclose(b);
        return 1;
    }
    if (fread(X, sizeof X, 1, a) != 1 || fread(py, sizeof py, 1, b) != 1) {
        fprintf(stderr, "cannot read complete benchmark data\n");
        fclose(a);
        fclose(b);
        return 1;
    }
    fclose(a);
    fclose(b);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ROWS; i++) c[i] = classify(X[i]);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ns = (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
    int mismatches = 0;
    for (int i = 0; i < ROWS; i++) {
        if (c[i] != py[i]) mismatches++;
    }
    printf("C: %.0f ns/row, prediction mismatches: %d/%d\n", ns / ROWS, mismatches, ROWS);
    if (mismatches != 0) {
        fprintf(stderr, "C predictions differ from Python\n");
        return 2;
    }
    return 0;
}
