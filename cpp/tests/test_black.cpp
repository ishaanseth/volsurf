#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "volsurf/black.hpp"

namespace vs = volsurf;

namespace {

// Reference values computed with 50-digit arithmetic (mpmath) from the defining formulas.
struct PriceRef {
  double forward, strike, t, sigma;
  bool call;
  double price;
};
constexpr PriceRef kPrices[] = {
    {100000.0, 100000.0, 0.25, 0.5, true, 9947.6449660225785959},
    {100000.0, 150000.0, 0.02, 0.6, true, 0.001779443423242284839},
    {100000.0, 60000.0, 0.01, 0.9, false, 8.0086983309614059839e-6},
    {65000.0, 30000.0, 0.005, 1.2, false, 1.6216595966993316073e-17},
    {90000.0, 500000.0, 0.05, 0.8, true, 1.7677282929357794054e-18},
    {100000.0, 101000.0, 0.0005, 0.4, true, 60.174037037538799385},
    {100000.0, 50000.0, 1.5, 2.5, true, 91255.616260984568975},
    {100000.0, 100000.0, 0.0001, 0.3, false, 119.68263923943840556},
};
constexpr double kErfcx[][2] = {
    {-3.0, 16205.988853999586625}, {-0.3, 1.4537492328427655735}, {0.0, 1.0},
    {0.2, 0.80901951990158074176}, {1.5, 0.32158541645431750235}, {3.9, 0.14031418160068973267},
    {4.1, 0.13383411641865198274}, {12.0, 0.04685422101489376262}, {100.0, 0.0056416137829894329036},
};

double richardson(auto&& f, double x, double h) {
  const auto central = [&](double d) { return (f(x + d) - f(x - d)) / (2.0 * d); };
  return (4.0 * central(0.5 * h) - central(h)) / 3.0;
}

}  // namespace

TEST(Erfcx, MatchesHighPrecision) {
  for (const auto& r : kErfcx) EXPECT_NEAR(vs::erfcx(r[0]) / r[1], 1.0, 5e-16 * 4) << r[0];
}

TEST(Black, MatchesHighPrecisionIncludingDeepWings) {
  for (const auto& r : kPrices) {
    const double p = vs::black_price(r.forward, r.strike, r.t, r.sigma, r.call);
    EXPECT_NEAR(p / r.price, 1.0, 2e-12) << r.strike << " " << r.t;
  }
}

TEST(Black, ZeroVolatilityIsIntrinsic) {
  EXPECT_DOUBLE_EQ(vs::black_price(100.0, 90.0, 1.0, 0.0, true), 10.0);
  EXPECT_DOUBLE_EQ(vs::black_price(100.0, 90.0, 0.0, 0.5, false), 0.0);
}

TEST(Black, PutCallParityInCoin) {
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> k(0.3, 3.0), v(0.1, 2.0), t(0.001, 1.5);
  for (int i = 0; i < 2000; ++i) {
    const double f = 80000.0, strike = f * k(rng), sigma = v(rng), tau = t(rng);
    const double c = vs::inverse_price(f, strike, tau, sigma, true);
    const double p = vs::inverse_price(f, strike, tau, sigma, false);
    ASSERT_NEAR(c - p, 1.0 - strike / f, 1e-14);
  }
}

TEST(Black, InversePriceIsTheCoinMeasureExpectation) {
  // E_USD[(S-K)^+]/F computed by quadrature of the coin payoff under the coin measure, where
  // ln(S/F) ~ N(+s^2/2, s^2): the change of numeraire behind "coin price = V/F".
  const double f = 100000.0, k = 110000.0, t = 0.3, sigma = 0.7, s = sigma * std::sqrt(t);
  double sum = 0.0;
  const int n = 200000;
  for (int i = 0; i <= n; ++i) {
    const double z = -10.0 + 20.0 * i / n;
    const double spot = f * std::exp(0.5 * s * s + s * z);
    const double w = (i == 0 || i == n) ? 0.5 : 1.0;
    sum += w * std::max(spot - k, 0.0) / spot * vs::norm_pdf(z);
  }
  EXPECT_NEAR(sum * 20.0 / n, vs::inverse_price(f, k, t, sigma, true), 1e-9);
}

TEST(Greeks, MatchFiniteDifferences) {
  std::mt19937_64 rng(2);
  std::uniform_real_distribution<double> k(0.6, 1.6), v(0.2, 1.5), t(0.01, 1.0);
  for (int i = 0; i < 400; ++i) {
    const double f = 1.0, strike = k(rng), sigma = v(rng), tau = t(rng);
    const bool call = (i % 2) == 0;
    const vs::Greeks g = vs::black_greeks(f, strike, tau, sigma, call);
    const auto price_f = [&](double x) { return vs::black_price(x, strike, tau, sigma, call); };
    const auto coin_f = [&](double x) { return vs::inverse_price(x, strike, tau, sigma, call); };
    const auto price_v = [&](double x) { return vs::black_price(f, strike, tau, x, call); };
    const auto price_t = [&](double x) { return vs::black_price(f, strike, x, sigma, call); };
    const auto delta_f = [&](double x) { return vs::black_greeks(x, strike, tau, sigma, call).delta; };
    const auto delta_v = [&](double x) { return vs::black_greeks(f, strike, tau, x, call).delta; };
    const auto vega_v = [&](double x) { return vs::black_greeks(f, strike, tau, x, call).vega; };
    const auto cdelta_f = [&](double x) { return vs::black_greeks(x, strike, tau, sigma, call).coin_delta; };
    const double hf = 1e-3 * std::min(1.0, sigma * std::sqrt(tau) * 10.0), hv = 1e-3;
    ASSERT_NEAR(g.delta, richardson(price_f, f, hf), 1e-7);
    ASSERT_NEAR(g.gamma, richardson(delta_f, f, hf), 1e-5 * (1.0 + g.gamma));
    ASSERT_NEAR(g.vega, richardson(price_v, sigma, hv), 1e-7);
    ASSERT_NEAR(g.theta, -richardson(price_t, tau, 1e-3 * tau), 1e-6 * (1.0 + std::abs(g.theta)));
    ASSERT_NEAR(g.vanna, richardson(delta_v, sigma, hv), 1e-6 * (1.0 + std::abs(g.vanna)));
    ASSERT_NEAR(g.volga, richardson(vega_v, sigma, hv), 1e-5 * (1.0 + std::abs(g.volga)));
    ASSERT_NEAR(g.coin_delta, richardson(coin_f, f, hf), 1e-7);
    ASSERT_NEAR(g.coin_gamma, richardson(cdelta_f, f, hf), 1e-5 * (1.0 + std::abs(g.coin_gamma)));
    ASSERT_NEAR(g.premium_delta, g.delta - g.coin_price, 1e-15);
  }
}

TEST(Greeks, PremiumDeltaIsStrikeRatioTimesN2) {
  const double f = 95000.0, k = 100000.0, t = 0.1, sigma = 0.55, s = sigma * std::sqrt(t);
  const double d2 = std::log(f / k) / s - 0.5 * s;
  EXPECT_NEAR(vs::black_greeks(f, k, t, sigma, true).premium_delta, k / f * vs::norm_cdf(d2), 1e-14);
  EXPECT_NEAR(vs::black_greeks(f, k, t, sigma, false).premium_delta, -k / f * vs::norm_cdf(-d2), 1e-14);
}

TEST(ImpliedVol, RoundTripsOverTheWholeUsefulRange) {
  // Recovered volatility is compared through the attainable accuracy: an error of a few ulp in the
  // price moves the volatility by price_eps / vega, which no solver can beat.
  int worst_iterations = 0;
  for (double x = -3.0; x <= 3.0; x += 0.05) {
    for (double s = 0.004; s <= 6.0; s *= 1.12) {
      const double f = 100000.0, k = f * std::exp(x);
      const bool call = x >= 0.0;  // out of the money, where the price carries the information
      const double c = vs::inverse_price(f, k, 1.0, s, call);
      if (!(c > 1e-290)) continue;
      int it = 0;
      const double got = vs::implied_total_vol(c, f, k, call, &it);
      const double vega = vs::black_greeks(f, k, 1.0, s, call).coin_vega;
      const double attainable = 4e-16 * c / (vega * s) * (1.0 + x * x / (s * s) + s * s);
      ASSERT_NEAR(got / s, 1.0, 1e-13 + 40.0 * attainable) << "x=" << x << " s=" << s << " it=" << it;
      worst_iterations = std::max(worst_iterations, it);
    }
  }
  EXPECT_LE(worst_iterations, 9);
}

TEST(ImpliedVol, SmallTotalVolatilityFarFromTheMoney) {
  // The first Halley step from the inflection point lands where the price is about 1e-307. An overflow there
  // once produced a step of zero, which looked like convergence.
  for (double s = 0.0005; s < 0.05; s *= 1.13) {
    for (double z = 0.1; z < 12.0; z += 0.37) {
      for (const bool call : {true, false}) {
        const double k = std::exp(call ? z * s : -z * s);
        const double price = vs::inverse_price(1.0, k, 1.0, s, call);
        if (price < 1e-30) continue;
        ASSERT_NEAR(vs::implied_vol(price, 1.0, k, 1.0, call) / s, 1.0, 1e-9) << "s=" << s << " z=" << z;
      }
    }
  }
}

TEST(ImpliedVol, RejectsPricesOutsideTheArbitrageBounds) {
  const double f = 100.0;
  EXPECT_TRUE(std::isnan(vs::implied_vol(0.0, f, 110.0, 1.0, true)));
  EXPECT_TRUE(std::isnan(vs::implied_vol(1.0, f, 110.0, 1.0, true)));         // a call is worth less than one coin
  EXPECT_TRUE(std::isnan(vs::implied_vol(0.0999, f, 90.0, 1.0, true)));       // below intrinsic
  EXPECT_TRUE(std::isnan(vs::implied_vol(0.9, f, 90.0, 1.0, false)));         // a put is worth less than K/F
  EXPECT_TRUE(std::isnan(vs::implied_vol(std::nan(""), f, 90.0, 1.0, true)));
  EXPECT_TRUE(std::isnan(vs::implied_vol(0.05, f, 90.0, 0.0, true)));
}
