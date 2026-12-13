#include <array>
#include <chrono>
#include <cstdio>
#include <onnxruntime_cxx_api.h>
struct Policy {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "apex"};
  Ort::SessionOptions opts;
  Ort::Session session{nullptr};
  Ort::MemoryInfo memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<float, 30> x{};
  std::array<float, 2> y{};
  int64_t xs[2] = {1, 30}, ys[2] = {1, 2};
  Ort::Value input =
      Ort::Value::CreateTensor<float>(memory, x.data(), x.size(), xs, 2);
  Ort::Value output =
      Ort::Value::CreateTensor<float>(memory, y.data(), y.size(), ys, 2);
  const char *in = "sensors", *out = "action";
  explicit Policy(const char *path) {
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    session = Ort::Session(env, path, opts);
  }
};
extern "C" Policy *load_policy(const char *path) {
  try {
    return new Policy(path);
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return nullptr;
  }
}
extern "C" void release_policy(Policy *p) { delete p; }
extern "C" double infer(Policy *p, const float *x, float *y) {
  try {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    std::copy_n(x, 30, p->x.begin());
    p->session.Run(Ort::RunOptions{nullptr}, &p->in, &p->input, 1, &p->out,
                   &p->output, 1);
    std::copy_n(p->y.begin(), 2, y);
    return std::chrono::duration<double, std::micro>(Clock::now() - start)
        .count();
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
