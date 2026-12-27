#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "volsurf/black.hpp"
#include "volsurf/heston.hpp"

namespace vs = volsurf;

namespace {

// Alan Lewis's reference prices, as tabulated in QuantLib's test-suite/hestonmodel.cpp
// (testAlanLewisReferencePrices): S = 100, r = 1%, q = 2%, T = 1.
constexpr vs::HestonParams kLewis{0.04, 4.0, 0.25, 1.0, -0.5};
struct LewisRow {
  double strike, put, call;
};
constexpr LewisRow kLewisRows[] = {
    {80.0, 7.958878113256768285213263077598987193482161301733, 26.774758743998854221382195325726949201687074848341},
    {90.0, 12.017966707346304987709573290236471654992071308187, 20.933349000596710388139445766564068085476194042256},
    {100.0, 17.055270961270109413522653999411000974895436309183, 16.070154917028834278213466703938231827658768230714},
    {110.0, 23.017825898442800538908781834822560777763225722188, 12.132211516709844867860534767549426052805766831181},
    {120.0, 29.811026202682471843340682293165857439167301370697, 9.024913483457835636553375454092357136489051667150},
};
// Fang and Oosterlee (2008), "A novel pricing method for European options based on Fourier-cosine series
// expansions", Heston tests with S = K = 100 and zero rates.
constexpr vs::HestonParams kFangOosterlee{0.0175, 1.5768, 0.0398, 0.5751, -0.5711};

}  // namespace

TEST(Heston, MatchesLewisReferencePrices) {
  const double forward = 100.0 * std::exp(0.01 - 0.02), df = std::exp(-0.01);
  for (const auto& r : kLewisRows) {
    EXPECT_NEAR(df * vs::heston_price(kLewis, forward, r.strike, 1.0, true), r.call, 1e-11) << r.strike;
    EXPECT_NEAR(df * vs::heston_price(kLewis, forward, r.strike, 1.0, false), r.put, 1e-11) << r.strike;
  }
}

TEST(Heston, MatchesFangOosterlee) {
  EXPECT_NEAR(vs::heston_price(kFangOosterlee, 100.0, 100.0, 1.0, true), 5.785155450, 5e-8);
  EXPECT_NEAR(vs::heston_price(kFangOosterlee, 100.0, 100.0, 10.0, true), 22.318945791, 5e-8);
}

TEST(Heston, CollapsesToBlackWhenVolOfVolVanishes) {
  const vs::HestonParams p{0.36, 1.0, 0.36, 1e-5, 0.0};
  for (const double k : {60.0, 100.0, 170.0}) {
    EXPECT_NEAR(vs::heston_price(p, 100.0, k, 0.5, true), vs::black_price(100.0, k, 0.5, 0.6, true), 1e-8);
  }
}

TEST(Heston, ParityBoundsAndConvexityOnBitcoinLikeSmiles) {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int i = 0; i < 60; ++i) {
    const vs::HestonParams p{0.1 + u(rng), 0.5 + 8.0 * u(rng), 0.1 + 0.8 * u(rng), 0.3 + 3.0 * u(rng),
                             -0.9 + 1.5 * u(rng)};
    const double t = std::array{1.0 / 365.0, 7.0 / 365.0, 0.1, 1.0}[static_cast<std::size_t>(i % 4)];
    const double width = 4.0 * std::sqrt((p.v0 + p.vbar) * t);
    std::vector<double> k(41), c(41), q(41);
    for (std::size_t j = 0; j < k.size(); ++j) k[j] = 100.0 * std::exp(width * (static_cast<double>(j) / 20.0 - 1.0));
    vs::heston_prices(p, 100.0, t, k, true, c);
    vs::heston_prices(p, 100.0, t, k, false, q);
    for (std::size_t j = 0; j < k.size(); ++j) {
      ASSERT_NEAR(c[j] - q[j], 100.0 - k[j], 1e-9);
      if (j == 0 || j + 1 == k.size()) continue;
      const double left = (c[j] - c[j - 1]) / (k[j] - k[j - 1]);
      const double right = (c[j + 1] - c[j]) / (k[j + 1] - k[j]);
      ASSERT_LE(right, 1e-9);
      ASSERT_GE(right - left, -1e-9);
    }
  }
}

TEST(Heston, MonteCarloAgreesAndIsAMartingale) {
  const double forward = 100.0;
  const vs::HestonParams btc{0.35, 3.0, 0.45, 1.8, -0.25};
  struct Case {
    vs::HestonParams p;
    double strike, t;
  };
  for (const Case& c : {Case{kLewis, 100.0, 1.0}, Case{btc, 100.0, 0.25}, Case{btc, 130.0, 0.25}}) {
    const auto mc = vs::heston_mc(c.p, forward, c.strike, c.t, true, 100000, 100, 11);
    EXPECT_NEAR(mc.price, vs::heston_price(c.p, forward, c.strike, c.t, true), 4.0 * mc.std_error);
    EXPECT_NEAR(mc.forward_mean, forward, 4.0 * mc.forward_std_error);
  }
}

TEST(Heston, MonteCarloDoesNotDependOnThreadCount) {
  const auto a = vs::heston_mc(kLewis, 100.0, 100.0, 1.0, true, 20000, 20, 5, 1);
  const auto b = vs::heston_mc(kLewis, 100.0, 100.0, 1.0, true, 20000, 20, 5, 7);
  EXPECT_EQ(a.price, b.price);
  EXPECT_EQ(a.std_error, b.std_error);
}

TEST(Heston, RejectsBadInput) {
  EXPECT_THROW(vs::heston_price({0.04, 1.0, 0.04, 0.5, 1.0}, 100.0, 100.0, 1.0, true), std::invalid_argument);
  EXPECT_THROW(vs::heston_price(kLewis, 100.0, -1.0, 1.0, true), std::invalid_argument);
  EXPECT_THROW(vs::heston_mc(kLewis, 100.0, 100.0, 1.0, true, 1, 10, 1), std::invalid_argument);
}

TEST(Heston, DegenerateAndExtremeInput) {
  const auto now = vs::heston_mc(kLewis, 100.0, 90.0, 0.0, true, 10, 10, 1);
  EXPECT_EQ(now.price, 10.0);
  EXPECT_EQ(now.forward_mean, 100.0);
  const auto still = vs::heston_mc({0.0, 1.0, 0.0, 0.5, 0.0}, 100.0, 110.0, 1.0, false, 10, 10, 1);
  EXPECT_EQ(still.price, 10.0);
  EXPECT_THROW(vs::heston_mc(kLewis, 100.0, 90.0, -1.0, true, 10, 10, 1), std::invalid_argument);
  // hundreds of thousands of standard deviations away: refuse instead of integrating a million panels
  EXPECT_THROW(vs::heston_price({1e-8, 1.0, 1e-8, 0.5, 0.0}, 100.0, 150.0, 1e-4, true), std::invalid_argument);
}
