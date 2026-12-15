#include "bridge.cpp"

extern "C" void manual(const Step *steps, int mode, int rows, int hidden, int outputs) {
  auto multiply = [&](int index) {
    const auto &step = steps[index];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, step.cols, step.inner,
                1.f, step.left, step.lstride, step.right, step.rstride, 0.f, step.result, step.stride);
  };
  multiply(0);
  if (mode == 0) return;
  if (mode == 3) multiply(1);
  const auto &pair = steps[mode == 3 ? 2 : 1];
  bool normalize = mode == 1 || mode == 4;
  for (int row = 0; row < rows; ++row) {
    float score = dot(pair.left + row * pair.lstride, pair.right + row * pair.rstride, pair.inner);
    pair.result[row] = normalize ? 1.f / std::sqrt(score / hidden + 1.e-6f)
                                 : score / std::sqrt(float(hidden));
  }
  if (mode == 3) {
    for (int index = 0; index < rows * hidden; ++index)
      steps[3].result[index] = std::max(steps[0].result[index], 0.f);
    multiply(4);
  }
  if (mode == 4 || mode == 5) multiply(2);
  const auto &last = steps[mode == 3 ? 5 : mode >= 4 ? 3 : 2];
  for (int row = 0; row < rows; ++row)
    for (int index = 0; index < outputs; ++index)
      last.result[row * outputs + index] = last.left[row * last.lstride + index] * pair.result[row];
}
