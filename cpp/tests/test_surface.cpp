#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "volsurf/black.hpp"
#include "volsurf/lm.hpp"
#include "volsurf/surface.hpp"
#include "volsurf/svi.hpp"

namespace vs = volsurf;

namespace {

struct Snapshot {
  std::vector<double> t;
  std::vector<std::vector<vs::Cell>> cells;
  [[nodiscard]] std::vector<vs::SliceInput> input() const {
    std::vector<vs::SliceInput> out;
    for (std::size_t i = 0; i < t.size(); ++i) out.push_back({t[i], cells[i]});
    return out;
  }
};

// Volatilities from a known SSVI surface at strikes spread over +-2 standard deviations, plus noise.
Snapshot synthetic(const vs::Ssvi& p, double noise, unsigned seed, int strikes = 11) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z(0.0, 1.0);
  Snapshot s;
  for (const double days : {2.0, 9.0, 30.0, 90.0, 270.0}) {
    const double t = days / 365.0, theta = 0.3 * t;
    const vs::Svi slice = p.slice(theta);
    std::vector<vs::Cell> c;
    for (int j = 0; j < strikes; ++j) {
      const double k = std::sqrt(theta) * (4.0 * j / (strikes - 1) - 2.0);
      c.push_back({k, std::sqrt(slice.w(k) / t) + noise * z(rng), 1.0});
    }
    s.t.push_back(t);
    s.cells.push_back(c);
  }
  return s;
}

}  // namespace

TEST(Svi, JetMatchesFiniteDifferences) {
  const vs::Svi v{0.01, 0.12, -0.35, 0.03, 0.09};
  for (double k = -0.8; k <= 0.8; k += 0.1) {
    const double h = 1e-4;
    const vs::Jet j = v.jet(k);
    EXPECT_NEAR(j.d1, (v.w(k + h) - v.w(k - h)) / (2 * h), 1e-7);
    EXPECT_NEAR(j.d2, (v.jet(k + h).d1 - v.jet(k - h).d1) / (2 * h), 1e-6);
  }
}

TEST(Ssvi, RawSviFormEqualsTheDefinition) {
  const vs::Ssvi p{-0.3, 1.1, 0.4};
  const double theta = 0.04, f = p.phi(theta);
  const vs::Svi s = p.slice(theta);
  for (double k = -1.0; k <= 1.0; k += 0.125) {
    const double y = f * k + p.rho;
    const double direct = 0.5 * theta * (1.0 + p.rho * f * k + std::sqrt(y * y + 1.0 - p.rho * p.rho));
    EXPECT_NEAR(s.w(k), direct, 1e-15);
  }
  EXPECT_NEAR(s.w(0.0), theta, 1e-16);
}

TEST(Ssvi, ConditionsImplyNoButterflyAndNoCalendarArbitrage) {
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int i = 0; i < 400; ++i) {
    vs::Ssvi p{1.9 * u(rng) - 0.95, 0.0, 0.5 * u(rng) + 1e-3};
    p.eta = 2.0 * u(rng) / (1.0 + std::abs(p.rho)) + 1e-9;
    p.gamma = std::min(p.gamma, 0.5);
    if (!p.arbitrage_free()) continue;
    const double theta = std::exp(-9.0 + 9.0 * u(rng));
    const vs::Svi near = p.slice(theta), far = p.slice(theta * (1.0 + u(rng)));
    for (double z = -12.0; z <= 12.0; z += 0.05) {
      const double k = z * std::sqrt(theta);
      ASSERT_GE(vs::durrleman_g(k, near.jet(k)), -1e-10);
      ASSERT_GE(far.w(k) - near.w(k), -1e-14);
    }
  }
}

TEST(Durrleman, SignMatchesTheConvexityOfBlackPrices) {
  // A slice with a known butterfly violation (Vogt's example in Gatheral and Jacquier 2014).
  const vs::Svi vogt{-0.0410, 0.1331, 0.3060, 0.3586, 0.4153};
  int negative = 0;
  for (double k = -1.4; k <= 1.4; k += 0.05) {
    const auto call = [&](double x) { return vs::black_price(1.0, std::exp(x), 1.0, std::sqrt(vogt.w(x)), true); };
    const double h = 1e-3, strike = std::exp(k);
    // density = d2C/dK2, from derivatives in k = ln K
    const double c1 = (call(k + h) - call(k - h)) / (2 * h);
    const double c2 = (call(k + h) - 2 * call(k) + call(k - h)) / (h * h);
    const double density = (c2 - c1) / (strike * strike);
    const double g = vs::durrleman_g(k, vogt.jet(k));
    if (std::abs(g) > 1e-3) {
      EXPECT_EQ(g > 0.0, density > 0.0) << k;
    }
    negative += g < 0.0;
  }
  EXPECT_GT(negative, 0);
}

TEST(LevenbergMarquardt, SolvesRosenbrock) {
  std::vector<double> p{-1.2, 1.0};
  const auto res = vs::levenberg_marquardt(
      std::span<double>(p), 2, [](std::span<const double> x, std::span<double> r, std::span<double> j) {
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
        if (!j.empty()) {
          j[0] = -20.0 * x[0];
          j[1] = 10.0;
          j[2] = -1.0;
          j[3] = 0.0;
        }
      });
  EXPECT_NEAR(p[0], 1.0, 1e-8);
  EXPECT_NEAR(p[1], 1.0, 1e-8);
  EXPECT_LT(res.cost, 1e-16);
}

TEST(LevenbergMarquardt, RobustResidualIsPseudoHuber) {
  for (const double r : {-3.0, -1e-9, 0.0, 0.4, 25.0}) {
    double slope = 0.0, unused = 0.0;
    const double out = vs::robust_residual(r, 1.5, slope);
    EXPECT_NEAR(0.5 * out * out, 2.25 * (std::sqrt(1.0 + r * r / 2.25) - 1.0), 1e-12);
    const double h = 1e-5;
    EXPECT_NEAR(slope, (vs::robust_residual(r + h, 1.5, unused) - vs::robust_residual(r - h, 1.5, unused)) / (2 * h),
                1e-8);
  }
}

TEST(LevenbergMarquardt, RobustResidualKeepsGrowingWhereItsSquareOverflows) {
  double slope = 0.0;
  const double small = vs::robust_residual(1e10, 1.0, slope);
  const double large = vs::robust_residual(1e200, 1.0, slope);
  EXPECT_GT(large, small);
  EXPECT_TRUE(std::isfinite(large));
}

TEST(SpreadMargin, SignMatchesTheSlopeOfBlackPrices) {
  // A wing slope close to 2 can keep g positive on a finite range while calls get dearer with the strike.
  int negative = 0;
  for (const vs::Svi& v : {vs::Svi{0.02, 0.1, -0.3, 0.0, 0.1}, vs::Svi{0.001, 1.6, 0.24, 0.0, 0.02},
                           vs::Svi{0.05, 1.9, -0.04, 0.3, 0.2}}) {
    for (double k = -1.5; k <= 1.5; k += 0.05) {
      const auto call = [&](double strike) {
        return vs::black_price(1.0, strike, 1.0, std::sqrt(v.w(std::log(strike))), true);
      };
      const double x = std::exp(k), h = 1e-6 * x;
      const double slope = (call(x + h) - call(x - h)) / (2.0 * h);
      const double distance = std::min(-slope, 1.0 + slope);  // to the nearer bound of [-1, 0]
      if (std::abs(distance) < 1e-7) continue;
      const double margin = vs::spread_margin(k, v.jet(k));
      EXPECT_EQ(margin > 0.0, distance > 0.0) << k << " slope " << slope;
      negative += margin < 0.0 ? 1 : 0;
    }
  }
  EXPECT_GT(negative, 0);
}

TEST(Fit, RecoversNoiselessSsvi) {
  const vs::Ssvi truth{-0.25, 0.9, 0.42};
  const Snapshot s = synthetic(truth, 0.0, 1);
  const auto in = s.input();
  const vs::SsviFit f = vs::fit_ssvi(in);
  EXPECT_TRUE(f.params.arbitrage_free());
  for (std::size_t i = 0; i < in.size(); ++i) {
    const vs::Svi got = f.params.slice(f.theta[i]);
    for (const vs::Cell& c : in[i].cells) EXPECT_NEAR(std::sqrt(got.w(c.k) / in[i].t), c.vol, 1e-6);
  }
}

TEST(Fit, FreeSviRecoversNoiselessSvi) {
  const vs::Svi truth{0.004, 0.08, -0.45, 0.02, 0.06};
  std::vector<vs::Cell> cells;
  for (double k = -0.3; k <= 0.31; k += 0.05) cells.push_back({k, std::sqrt(truth.w(k) / 0.08), 1.0});
  const vs::SliceInput in{0.08, cells};
  const double theta = truth.w(0.0);
  const vs::SviFit f = vs::fit_svi(in, vs::Ssvi{-0.2, 1.0, 0.4}.slice(theta), theta);
  for (const auto& c : cells) EXPECT_NEAR(std::sqrt(f.svi.w(c.k) / 0.08), c.vol, 1e-6);
}

std::vector<vs::Svi> free_slices(std::span<const vs::SliceInput> in, const vs::SsviFit& f) {
  std::vector<vs::Svi> out;
  for (std::size_t i = 0; i < in.size(); ++i) {
    out.push_back(vs::fit_svi(in[i], f.params.slice(f.theta[i]), f.theta[i]).svi);
  }
  return out;
}

// The short expiry's wing, extended to k = 0.4, has the total variance of a volatility 0.21 above the long
// expiry's quote. A fit that goes one expiry at a time would push the long expiry up by that much; the joint
// fit has to share the misfit.
TEST(Fit, SteepShortWingDoesNotSpoilTheLongExpiry) {
  const vs::Svi near{0.0005, 0.12, 0.3, 0.0, 0.01}, far{0.012, 0.05, -0.1, 0.0, 0.25};
  std::vector<vs::Cell> a, b;
  for (double k = -0.08; k <= 0.081; k += 0.02) a.push_back({k, std::sqrt(near.w(k) / 0.01), 1.0});
  for (double k = -0.4; k <= 0.41; k += 0.1) b.push_back({k, std::sqrt(far.w(k) / 0.1), 1.0});
  const std::vector<vs::SliceInput> in{{0.01, a}, {0.1, b}};
  const vs::SsviFit f = vs::fit_ssvi(in);
  const auto out = vs::fit_constrained(in, f, free_slices(in, f));
  for (const auto& c : b) EXPECT_NEAR(std::sqrt(out.slices[1].jet(c.k).w / 0.1), c.vol, 0.10);
}

TEST(Fit, ConstrainedSurfaceIsArbitrageFreeOnTheGridHoweverNoisyTheInput) {
  for (unsigned seed = 0; seed < 40; ++seed) {
    const Snapshot s = synthetic({-0.2, 1.0, 0.4}, 0.06, seed, 7);
    const auto in = s.input();
    const vs::SsviFit f = vs::fit_ssvi(in);
    const auto out = vs::fit_constrained(in, f, free_slices(in, f));
    // Finer grids of our own, almost to the ends of the ranges that were repaired.
    const auto even = [](double reach) {
      std::vector<double> grid;
      for (int j = 0; j < 4000; ++j) grid.push_back(reach * ((j + 0.37) / 2000.0 - 1.0));
      return grid;
    };
    for (std::size_t i = 0; i < in.size(); ++i) {
      const double sd = std::sqrt(f.theta[i]);
      const auto c = vs::check_slice(out.slices[i], i > 0 ? &out.slices[i - 1] : nullptr, even(39.0 * sd), even(5.9 * sd), f.theta[i]);
      EXPECT_GE(out.checks[i].min_g, 0.0) << seed << " " << i;
      EXPECT_GE(out.checks[i].min_gap, 0.0) << seed << " " << i;
      EXPECT_GE(out.checks[i].min_spread, 0.0) << seed << " " << i;
      EXPECT_GE(c.min_spread, 0.0) << seed << " " << i;
      EXPECT_GE(c.min_g, 0.0) << seed << " " << i << " blend " << out.slices[i].blend;
      EXPECT_GE(c.min_gap, -1e-12) << seed << " " << i << " blend " << out.slices[i].blend;
    }
  }
}

TEST(Fit, ConstrainedStaysCloseToFreeOnCleanData) {
  const Snapshot s = synthetic({-0.2, 1.0, 0.4}, 0.002, 9, 15);
  const auto in = s.input();
  const vs::SsviFit f = vs::fit_ssvi(in);
  const auto out = vs::fit_constrained(in, f, free_slices(in, f));
  for (std::size_t i = 0; i < in.size(); ++i) {
    EXPECT_EQ(out.slices[i].blend, 0.0);
    for (const auto& c : in[i].cells) EXPECT_NEAR(std::sqrt(out.slices[i].jet(c.k).w / in[i].t), c.vol, 0.01);
  }
}

TEST(Baselines, FlatIsTheWeightedMedianAndLinearInterpolatesTotalVariance) {
  const std::vector<vs::Cell> c{{-0.1, 0.7, 1.0}, {0.0, 0.5, 1.0}, {0.1, 0.6, 3.0}};
  EXPECT_DOUBLE_EQ(vs::fit_flat(c), 0.6);
  EXPECT_NEAR(vs::linear_total_variance(0.5, c, -0.05), 0.5 * 0.5 * (0.49 + 0.25), 1e-15);
  EXPECT_NEAR(vs::linear_total_variance(0.5, c, -9.0), 0.5 * 0.49, 1e-15);
  EXPECT_NEAR(vs::linear_total_variance(0.5, c, 0.1), 0.5 * 0.36, 1e-15);
}

TEST(Fit, RejectsBadInput) {
  const std::vector<vs::Cell> unsorted{{0.1, 0.5, 1.0}, {0.0, 0.5, 1.0}};
  const std::vector<vs::Cell> good{{0.0, 0.5, 1.0}, {0.1, 0.5, 1.0}};
  EXPECT_THROW(vs::fit_flat({}), std::invalid_argument);
  EXPECT_THROW(vs::fit_flat(unsorted), std::invalid_argument);
  const std::vector<vs::SliceInput> reversed{{0.2, good}, {0.1, good}};
  EXPECT_THROW(vs::fit_ssvi(reversed), std::invalid_argument);
}
