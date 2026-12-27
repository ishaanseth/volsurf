// Black-76 prices, inverse (coin-settled) prices, Greeks and implied volatility.
//
// Notation: F forward (USD), K strike (USD), T years, sigma annual volatility, s = sigma sqrt(T),
// theta = +1 for calls and -1 for puts, d1 = ln(F/K)/s + s/2, d2 = d1 - s.
//
// A Deribit BTC option pays max(theta (S_T - K), 0) / S_T bitcoin. Under the USD forward measure its
// USD value is the undiscounted Black price V, and its coin price is c = V / F. The coin discount
// factor is 1 because bitcoin margin earns no interest on the exchange.
#pragma once

#include <cstddef>

namespace volsurf {

/// Scaled complementary error function exp(x^2) erfc(x); overflows only for x below about -26.
double erfcx(double x) noexcept;

double norm_pdf(double z) noexcept;
double norm_cdf(double z) noexcept;

/// Undiscounted Black-76 price in USD. s = 0 (or T = 0) returns the intrinsic value.
double black_price(double forward, double strike, double t, double sigma, bool is_call) noexcept;

/// Price in coin of the inverse option: black_price / forward.
double inverse_price(double forward, double strike, double t, double sigma, bool is_call) noexcept;

struct Greeks {
  double price;    ///< USD value V
  double delta;    ///< dV/dF
  double gamma;    ///< d2V/dF2
  double vega;     ///< dV/dsigma, per 1.00 of volatility
  double theta;    ///< dV/dt per year with F and sigma held fixed (negative for long options)
  double vanna;    ///< d2V/dF dsigma
  double volga;    ///< d2V/dsigma2
  // Coin quantities of the inverse option, c = V / F.
  double coin_price;
  double coin_delta;     ///< dc/dF = (delta - c) / F
  double coin_gamma;     ///< d2c/dF2
  double coin_vega;      ///< dc/dsigma
  double premium_delta;  ///< F dc/dF = delta - c = theta (K/F) N(theta d2): coins of forward to hold
};

Greeks black_greeks(double forward, double strike, double t, double sigma, bool is_call) noexcept;

/// Total volatility s = sigma sqrt(T) from an undiscounted price divided by the forward (the coin
/// price). NaN when the price is outside the open no-arbitrage interval. ``iterations`` is optional.
double implied_total_vol(double coin_price, double forward, double strike, bool is_call,
                         int* iterations = nullptr) noexcept;

/// Annual implied volatility from a coin price.
double implied_vol(double coin_price, double forward, double strike, double t, bool is_call) noexcept;

}  // namespace volsurf
