#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "volsurf/batch.hpp"
#include "volsurf/black.hpp"
#include "volsurf/parallel.hpp"

namespace vs = volsurf;

TEST(ParallelFor, CoversEveryIndexOnceAndRethrows) {
  std::vector<int> hits(10007, 0);
  vs::parallel_for(hits.size(), 13, 8, [&](std::size_t a, std::size_t b) {
    for (std::size_t i = a; i < b; ++i) ++hits[i];
  });
  for (const int h : hits) ASSERT_EQ(h, 1);
  EXPECT_THROW(vs::parallel_for(100, 1, 4,
                                [](std::size_t a, std::size_t) {
                                  if (a == 37) throw std::runtime_error("block 37");
                                }),
               std::runtime_error);
}

TEST(Batch, KernelsMatchScalarsForAnyThreadCount) {
  std::mt19937_64 rng(4);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const std::size_t n = 20001;
  std::vector<double> f(n), k(n), t(n), s(n), p1(n), p8(n), iv(n), g(12 * n);
  std::vector<std::uint8_t> c(n);
  for (std::size_t i = 0; i < n; ++i) {
    f[i] = 50000.0 + 70000.0 * u(rng);
    k[i] = f[i] * std::exp(0.6 * (u(rng) - 0.5));
    t[i] = 0.05 + u(rng);
    s[i] = 0.3 + u(rng);
    c[i] = k[i] > f[i] ? 1 : 0;  // out of the money: deep in-the-money prices do not determine the volatility
  }
  const vs::OptionColumns in{f, k, t, c};
  vs::inverse_prices(in, s, p1, 1);
  vs::inverse_prices(in, s, p8, 8);
  EXPECT_EQ(p1, p8);
  vs::implied_vols(in, p1, iv, 8);
  vs::greeks(in, s, g, 3);
  for (std::size_t i = 0; i < n; ++i) {
    ASSERT_EQ(p1[i], vs::inverse_price(f[i], k[i], t[i], s[i], c[i] != 0));
    ASSERT_NEAR(iv[i], s[i], 1e-9);
    ASSERT_EQ(g[12 * i + 11], vs::black_greeks(f[i], k[i], t[i], s[i], c[i] != 0).premium_delta);
  }
  EXPECT_THROW(vs::inverse_prices(in, std::span<const double>(s).first(5), p1, 1), std::invalid_argument);
}

TEST(Batch, SnapshotFitsDoNotDependOnThreadCount) {
  std::mt19937_64 rng(5);
  std::normal_distribution<double> z(0.0, 0.02);
  std::vector<std::int64_t> snaps{0}, cells{0};
  std::vector<double> t, k, vol, w;
  for (int s = 0; s < 24; ++s) {
    for (const double days : {3.0, 20.0, 80.0}) {
      const double theta = 0.3 * days / 365.0;
      const vs::Svi slice = vs::Ssvi{-0.2, 1.0, 0.4}.slice(theta);
      for (int j = -4; j <= 4; ++j) {
        k.push_back(0.5 * j * std::sqrt(theta));
        vol.push_back(std::sqrt(slice.w(k.back()) * 365.0 / days) + z(rng));
        w.push_back(1.0);
      }
      t.push_back(days / 365.0);
      cells.push_back(static_cast<std::int64_t>(k.size()));
    }
    snaps.push_back(static_cast<std::int64_t>(t.size()));
  }
  const vs::SnapshotColumns in{snaps, cells, t, k, vol, w};
  const auto one = vs::fit_snapshots(in, {}, vs::kFitFree | vs::kFitConstrained, 1);
  const auto many = vs::fit_snapshots(in, {}, vs::kFitFree | vs::kFitConstrained, 8);
  EXPECT_EQ(one.free_svi, many.free_svi);
  EXPECT_EQ(one.constrained, many.constrained);
  EXPECT_EQ(one.blend, many.blend);
  for (const double g : one.min_g) EXPECT_GE(g, -1e-12);
  snaps.back() -= 1;
  EXPECT_THROW(vs::fit_snapshots({snaps, cells, t, k, vol, w}, {}, 3U, 1), std::invalid_argument);
  for (const auto& break_it : {+[](vs::FitConfig& c) { c.check_points = 1; }, +[](vs::FitConfig& c) { c.repair_step = 0.0; },
                               +[](vs::FitConfig& c) { c.huber = std::nan(""); }}) {
    vs::FitConfig bad;
    break_it(bad);
    snaps.back() = static_cast<std::int64_t>(t.size());
    EXPECT_THROW(vs::fit_snapshots({snaps, cells, t, k, vol, w}, bad, 3U, 1), std::invalid_argument);
  }
}
