// Heston (1993) European prices by a Fourier integral, and a Monte Carlo check.
//
//   dF/F = sqrt(v) dW1,   dv = kappa (vbar - v) dt + xi sqrt(v) dW2,   d<W1, W2> = rho dt
//
// Prices are undiscounted and written on the forward F, like black_price.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace volsurf {

struct HestonParams {
  double v0;     ///< initial variance
  double kappa;  ///< mean-reversion speed
  double vbar;   ///< long-run variance
  double xi;     ///< volatility of variance
  double rho;    ///< correlation between forward and variance
};

/// Throws std::invalid_argument unless v0, vbar >= 0, kappa, xi > 0 and |rho| < 1.
void validate(const HestonParams& p);

/// Undiscounted prices for many strikes at one maturity; the characteristic function is evaluated
/// once per node and shared by all strikes.
void heston_prices(const HestonParams& p, double forward, double t, std::span<const double> strikes, bool is_call,
                   std::span<double> out);

double heston_price(const HestonParams& p, double forward, double strike, double t, bool is_call);

struct McResult {
  double price;
  double std_error;
  double forward_mean;       ///< simulated E[F_T]; must equal the forward
  double forward_std_error;
};

/// Andersen's quadratic-exponential scheme with the martingale correction and antithetic pairs.
/// The result depends on the seed only, not on the number of threads.
McResult heston_mc(const HestonParams& p, double forward, double strike, double t, bool is_call, std::size_t pairs,
                   std::size_t steps, std::uint64_t seed, unsigned threads = 0);

}  // namespace volsurf
