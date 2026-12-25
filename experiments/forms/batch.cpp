#include "control.cpp"

extern "C" void batch(const Step *steps, int count, int rows, int block, int hidden, int outputs,
                      int mode, int repeats) {
  if (mode < 0) {
    for (int iteration = 0; iteration < repeats; ++iteration)
      execute(steps, count, rows, block, hidden);
  } else {
    for (int iteration = 0; iteration < repeats; ++iteration)
      manual(steps, mode, rows, hidden, outputs);
  }
}
