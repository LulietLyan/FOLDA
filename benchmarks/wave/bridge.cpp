#include "gqa.cpp"
#include "folda/row_graph.h"

extern "C" void project(int m, int k, int n, int branches, int workers, int ne,
                        folda::rows::Step *steps, float *x, float *gain, float *weights, float *y,
                        float *work) {
  folda::rows::project(m, k, n, branches, workers, ne, steps, x, gain, weights, y, work);
}

extern "C" void attention(int s, int d, int workers, int ne, int size, Range *ranges, Tile *tiles,
                          folda::placement::Step *events, folda::placement::Slots *offsets,
                          float *q, float *k, float *v, float *y, float *work) {
  if (svcntsw() != 16 || s % 64 || d % 64 || workers != 3)
    std::abort();
  folda::placement::execute<false, true>(s, d, workers, ne, size, 0, 0, 1, 0, ranges, tiles, events,
                                         offsets, q, k, v, y, work, nullptr);
}
