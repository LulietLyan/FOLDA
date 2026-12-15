#include "bridge.cpp"

struct Pair {
  int anchor, detail;
  float coefficient;
};

struct Call {
  int mode, rows, width, hidden, outputs, split, rank, pair_count;
  const Pair *pairs;
  const float *input, *other, *weights, *reader;
  float *out, *work, *scratch, *extra;
  const double *precise;
  double *wide_input, *wide_output;
};

static void multiply(int rows, int width, int cols, const float *input,
                     const float *basis, float *result) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, width,
              1.f, input, width, basis, cols, 0.f, result, cols);
}

static void evaluate(const Call &call) {
  const int rows = call.rows, width = call.width, split = call.split;
  const int hidden = call.hidden, outputs = call.outputs, rank = call.rank;
  const float *input = call.input;
  if (call.mode == 0 || call.mode == 1 || call.mode == 2) {
    multiply(rows, split, rank, input, call.weights, call.work);
    if (split != width) {
      multiply(rows, width - split, rank, call.other, call.weights + split * rank, call.extra);
      for (int index = 0; index < rows * rank; ++index) call.work[index] += call.extra[index];
    }
    float *target = call.mode == 0 ? call.work : call.out;
    const int size = call.mode == 0 ? rank : outputs;
    if (call.mode != 0) multiply(rows, rank, outputs, call.work, call.reader, call.out);
    for (int row = 0; row < rows; ++row) {
      auto values = call.work + row * rank;
      float factor = 1.f / std::sqrt(dot(values, values, rank) / hidden + 1.e-6f);
      for (int col = 0; col < size; ++col) target[row * size + col] *= factor;
    }
    if (call.mode == 0) multiply(rows, rank, outputs, call.work, call.reader, call.out);
    return;
  }
  const int cols = outputs + width;
  if (call.mode == 4 || call.mode == 7) {
    for (int row = 0; row < rows; ++row) {
      double *dest = call.wide_input + row * width;
      for (int col = 0; col < split; ++col) dest[col] = input[row * split + col];
      for (int col = split; col < width; ++col) dest[col] = call.other[row * (width - split) + col - split];
    }
    const int precise_cols = call.mode == 7 ? width : cols;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, precise_cols, width, 1.,
                call.wide_input, width, call.precise, precise_cols, 0., call.wide_output, precise_cols);
    if (call.mode == 7) {
      for (int index = 0; index < rows * width; ++index)
        call.work[index] = float(call.wide_output[index]);
      multiply(rows, width, outputs, call.work, call.reader, call.out);
      for (int row = 0; row < rows; ++row) {
        const auto values = call.work + row * width;
        const float factor = 1.f / std::sqrt(dot(values, values, width) / hidden + 1.e-6f);
        for (int col = 0; col < outputs; ++col) call.out[row * outputs + col] *= factor;
      }
      return;
    }
    for (int row = 0; row < rows; ++row) {
      auto values = call.wide_output + row * cols;
      double sum = 0.;
      for (int col = 0; col < width; ++col)
        sum += values[outputs + col] * call.wide_input[row * width + col];
      double factor = 1. / std::sqrt(sum / hidden + 1.e-6);
      for (int col = 0; col < outputs; ++col)
        call.out[row * outputs + col] = float(values[col] * factor);
    }
    return;
  }
  if (call.pair_count || split != width) {
    for (int row = 0; row < rows; ++row) {
      auto dest = call.scratch + row * width;
      std::memcpy(dest, input + row * split, split * sizeof(float));
      if (width != split)
        std::memcpy(dest + split, call.other + row * (width - split), (width - split) * sizeof(float));
      for (int index = 0; index < call.pair_count; ++index) {
        const auto pair = call.pairs[index];
        if (call.mode == 5)
          dest[pair.anchor] += pair.coefficient * dest[pair.detail];
        else
          dest[pair.anchor] = std::fma(pair.coefficient, dest[pair.detail], dest[pair.anchor]);
      }
    }
    input = call.scratch;
  }
  multiply(rows, width, cols, input, call.weights, call.work);
  for (int row = 0; row < rows; ++row) {
    auto values = call.work + row * cols;
    float sum = dot(values + outputs, call.mode == 6 ? values + outputs : input + row * width, width);
    float factor = 1.f / std::sqrt(sum / hidden + 1.e-6f);
    for (int col = 0; col < outputs; ++col)
      call.out[row * outputs + col] = values[col] * factor;
  }
}

extern "C" void run(const Call *calls, int requests) {
  for (int index = 0; index < requests; ++index) evaluate(calls[index]);
}
