#include <benchmark/benchmark.h>

#include <cmath>
#include <random>
#include <vector>

#include "volsurf/batch.hpp"
#include "volsurf/black.hpp"
#include "volsurf/heston.hpp"

namespace vs = volsurf;

namespace {

struct Options {
  std::vector<double> f, k, t, s, p;
  std::vector<std::uint8_t> c;
  explicit Options(std::size_t n) : f(n), k(n), t(n), s(n), p(n), c(n) {
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
      f[i] = 90000.0;
      t[i] = (1.0 + 200.0 * u(rng)) / 365.0;
      s[i] = 0.35 + 0.6 * u(rng);
      k[i] = f[i] * std::exp(s[i] * std::sqrt(t[i]) * (4.0 * u(rng) - 2.0));
      c[i] = k[i] > f[i] ? 1 : 0;
    }
    vs::inverse_prices({f, k, t, c}, s, p, 1);
  }
};

void BM_InversePrice(benchmark::State& state) {
  const Options o(4096);
  std::vector<double> out(o.f.size());
  for (auto _ : state) {
    vs::inverse_prices({o.f, o.k, o.t, o.c}, o.s, out, 1);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(out.size()));
}
BENCHMARK(BM_InversePrice);

void BM_ImpliedVol(benchmark::State& state) {
  const Options o(4096);
  std::vector<double> out(o.f.size());
  for (auto _ : state) {
    vs::implied_vols({o.f, o.k, o.t, o.c}, o.p, out, 1);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(out.size()));
}
BENCHMARK(BM_ImpliedVol);

void BM_HestonSmile(benchmark::State& state) {
  std::vector<double> k(static_cast<std::size_t>(state.range(0))), out(k.size());
  for (std::size_t i = 0; i < k.size(); ++i) k[i] = 60.0 + 80.0 * static_cast<double>(i) / static_cast<double>(k.size());
  for (auto _ : state) {
    vs::heston_prices({0.35, 3.0, 0.45, 1.8, -0.25}, 100.0, 0.1, k, true, out);
    benchmark::DoNotOptimize(out.data());
  }
}
BENCHMARK(BM_HestonSmile)->Arg(1)->Arg(32);

}  // namespace

BENCHMARK_MAIN();
