#include "folda/row_queue.h"
#include <array>
#include <cstdlib>
#include <future>

static void check(bool condition) {
  if (!condition)
    std::abort();
}

int main() {
  folda::RowQueue queue(8);
  std::promise<void> started, release;
  auto gate = release.get_future();
  auto ready = started.get_future();
  std::array<int, 23> values{};
  queue.submit(0, values.size(), [&](int first, int count) {
    if (first == 8) {
      started.set_value();
      gate.wait();
    }
    std::fill_n(values.begin() + first, count, 1);
    if (first == 16)
      release.set_value();
  });
  ready.wait();
  int taken = queue.consume(0, 23, true, 8, [&](int first, int count) {
    if (first == 0)
      check(count == 8 && values[7] == 1 && values[8] == 0);
    else
      check(first == 8 && count == 15 && values[8] == 1);
  });
  check(taken == 7 && queue.take_cuts() == 1);
  for (int value : values)
    check(value == 1);

  for (int rows = 1; rows <= 127; ++rows) {
    std::array<std::array<int, 127>, 2> data{};
    for (int bank : {0, 1}) {
      queue.submit(bank, rows, [&, bank](int first, int count) {
        for (int row = first; row < first + count; ++row)
          ++data[bank][row];
      });
    }
    for (int bank : {1, 0}) {
      int cursor = 0, pieces = 0;
      queue.consume(bank, rows, (rows + bank) % 2, 11, [&](int first, int count) {
        check(first == cursor && count > 0 && first + count <= rows);
        for (int row = first; row < first + count; ++row)
          check(data[bank][row] == 1);
        cursor += count;
        ++pieces;
      });
      check(cursor == rows && pieces == 1 + queue.take_cuts());
    }
  }
}
