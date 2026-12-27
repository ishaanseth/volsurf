// SVI slices and the SSVI surface, in total variance w = sigma^2 T against k = ln(K/F).
//
// Raw SVI (Gatheral 2004):   w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))
// SSVI (Gatheral and Jacquier 2014):
//   w(k; theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
//   phi(theta) = eta theta^(-gamma) (1 + theta)^(gamma - 1).
#pragma once

#include <cmath>

#include "volsurf/black.hpp"

namespace volsurf {

/// Total variance with its first two derivatives in k.
struct Jet {
  double w, d1, d2;
};

struct Svi {
  double a, b, rho, m, s;

  [[nodiscard]] double w(double k) const noexcept {
    const double u = k - m;
    return a + b * (rho * u + std::sqrt(u * u + s * s));
  }
  [[nodiscard]] Jet jet(double k) const noexcept {
    const double u = k - m;
    const double q = std::sqrt(u * u + s * s);
    return {a + b * (rho * u + q), b * (rho + u / q), b * s * s / (q * q * q)};
  }
};

struct Ssvi {
  double rho, eta, gamma;

  [[nodiscard]] double phi(double theta) const noexcept {
    return eta * std::pow(theta, -gamma) * std::pow(1.0 + theta, gamma - 1.0);
  }
  /// The slice with at-the-money total variance theta, written as raw SVI.
  [[nodiscard]] Svi slice(double theta) const noexcept {
    const double f = phi(theta);
    const double c = std::sqrt(1.0 - rho * rho);
    return {0.5 * theta * c * c, 0.5 * theta * f, rho, -rho / f, c / f};
  }
  /// Sufficient conditions for no butterfly and no calendar arbitrage at every strike, given that
  /// theta does not decrease with maturity (Gatheral and Jacquier 2014, Theorems 4.1 and 4.2 with the
  /// power law of Section 4): eta (1 + |rho|) <= 2 and 0 < gamma <= 1/2.
  [[nodiscard]] bool arbitrage_free() const noexcept {
    return std::abs(rho) < 1.0 && eta > 0.0 && gamma > 0.0 && gamma <= 0.5 && eta * (1.0 + std::abs(rho)) <= 2.0;
  }
};

/// Durrleman's function; the risk-neutral density is proportional to it, so g < 0 means butterfly
/// arbitrage: g = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2.
[[nodiscard]] inline double durrleman_g(double k, const Jet& j) noexcept {
  const double p = 1.0 - 0.5 * k * j.d1 / j.w;
  return p * p - 0.25 * j.d1 * j.d1 * (1.0 / j.w + 0.25) + 0.5 * j.d2;
}

/// Margin in the vertical-spread condition -1 <= dC/dK <= 0, where dC/dK = n(d2) v' - N(d2) and v = sqrt(w).
/// Divided by n(d2), with M(x) = N(x) / n(x), the two sides are M(d2) - v' and M(-d2) + v'.
[[nodiscard]] inline double spread_margin(double k, const Jet& j) noexcept {
  const double v = std::sqrt(j.w);
  const double slope = 0.5 * j.d1 / v;
  const double d2 = -k / v - 0.5 * v;
  constexpr double root_half_pi = 1.2533141373155002512;
  constexpr double inv_root_2 = 0.70710678118654752440;
  const double below = root_half_pi * erfcx(-d2 * inv_root_2) - slope;
  const double above = root_half_pi * erfcx(d2 * inv_root_2) + slope;
  return below < above ? below : above;
}

}  // namespace volsurf
