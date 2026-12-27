#include "volsurf/black.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace volsurf {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934;
constexpr double kInvSqrt2 = 0.707106781186547524400844362105;

// W. J. Cody, "Rational Chebyshev approximations for the error function", Math. Comp. 23 (1969).
constexpr std::array<double, 5> kA{3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
                                   3.20937758913846947e03, 1.85777706184603153e-1};
constexpr std::array<double, 4> kB{2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
                                   2.84423683343917062e03};
constexpr std::array<double, 9> kC{5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
                                   2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
                                   2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8};
constexpr std::array<double, 8> kD{1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
                                   1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
                                   3.43936767414372164e03, 1.23033935480374942e03};
constexpr std::array<double, 6> kP{3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1,
                                   1.60837851487422766e-2, 6.58749161529837803e-4, 1.63153871373020978e-2};
constexpr std::array<double, 5> kQ{2.56852019228982242e00, 1.87295284992346047e00, 5.27905102951428412e-1,
                                   6.05183413124413191e-2, 2.33520497626869185e-3};

// erf(y) for 0 <= y <= 0.46875.
double erf_small(double y) noexcept {
  const double z = y * y;
  double num = kA[4] * z;
  double den = z;
  for (std::size_t i = 0; i < 3; ++i) {
    num = (num + kA[i]) * z;
    den = (den + kB[i]) * z;
  }
  return y * (num + kA[3]) / (den + kB[3]);
}

// erfcx(y) = exp(y^2) erfc(y) for y > 0.46875.
double erfcx_large(double y) noexcept {
  if (y <= 4.0) {
    double num = kC[8] * y;
    double den = y;
    for (std::size_t i = 0; i < 7; ++i) {
      num = (num + kC[i]) * y;
      den = (den + kD[i]) * y;
    }
    return (num + kC[7]) / (den + kD[7]);
  }
  const double z = 1.0 / (y * y);
  double num = kP[5] * z;
  double den = z;
  for (std::size_t i = 0; i < 4; ++i) {
    num = (num + kP[i]) * z;
    den = (den + kQ[i]) * z;
  }
  const double r = z * (num + kP[4]) / (den + kQ[4]);
  return (std::numbers::inv_sqrtpi - r) / y;
}

// Normalised out-of-the-money call b(x, s) = V / sqrt(F K) for x = ln(F/K) <= 0:
//   b = exp(x/2) N(h + t) - exp(-x/2) N(h - t),  h = x/s, t = s/2.
// With e = exp(-(h^2 + t^2)/2), both terms can be written without another exponential:
//   exp(x/2) N(-(h + t)) = e/2 erfcx((h + t)/sqrt 2),   exp(-x/2) N(h - t) = e/2 erfcx((t - h)/sqrt 2).
// The common factor keeps relative accuracy in the wings, and e is also the density in the vega.
struct OtmCall {
  double root;      // exp(x/2), the upper bound of b
  double inv_root;  // exp(-x/2)

  // m erfc(y) / 2, where m = exp(x/2) or exp(-x/2) and e exp(y^2) = m.
  static double tail(double y, double m, double e) noexcept {
    return 0.5 * (y <= 0.46875 ? m * (1.0 - erf_small(y)) : e * erfcx_large(y));
  }
  [[nodiscard]] double price(double h, double t, double e) const noexcept {
    const double lower = tail((t - h) * kInvSqrt2, inv_root, e);
    const double u = h + t;
    if (u <= 0.0) return std::max(0.0, tail(-u * kInvSqrt2, root, e) - lower);
    return std::max(0.0, root - tail(u * kInvSqrt2, root, e) - lower);
  }
  // Upper gap exp(x/2) - b as a sum of positive terms, accurate when b is close to its maximum.
  [[nodiscard]] double gap(double h, double t, double e) const noexcept {
    const double u = h + t;
    const double upper = u >= 0.0 ? tail(u * kInvSqrt2, root, e) : root - tail(-u * kInvSqrt2, root, e);
    return upper + tail((t - h) * kInvSqrt2, inv_root, e);
  }
};

double density(double h, double t) noexcept { return std::exp(-0.5 * (h * h + t * t)); }

enum class Branch { kLower, kMiddle, kUpper };

}  // namespace

double erfcx(double x) noexcept {
  if (std::abs(x) <= 0.46875) return std::exp(x * x) * (1.0 - std::copysign(erf_small(std::abs(x)), x));
  return x > 0.0 ? erfcx_large(x) : 2.0 * std::exp(x * x) - erfcx_large(-x);
}

double norm_pdf(double z) noexcept { return kInvSqrt2Pi * std::exp(-0.5 * z * z); }

double norm_cdf(double z) noexcept { return 0.5 * std::erfc(-z * kInvSqrt2); }

double black_price(double forward, double strike, double t, double sigma, bool is_call) noexcept {
  const double s = sigma * std::sqrt(std::max(t, 0.0));
  const double sign = is_call ? 1.0 : -1.0;
  const double intrinsic = std::max(sign * (forward - strike), 0.0);
  if (!(s > 0.0)) return std::isnan(s) ? kNaN : intrinsic;
  // Price the out-of-the-money side and add the intrinsic value: parity then holds to rounding.
  // In units of money exp(x/2) and exp(-x/2) are the smaller and the larger of forward and strike.
  const double h = -std::abs(std::log(forward / strike)) / s;
  const double t_half = 0.5 * s;
  const OtmCall otm{std::min(forward, strike), std::max(forward, strike)};
  return intrinsic + otm.price(h, t_half, otm.root * std::exp(-0.5 * (h + t_half) * (h + t_half)));
}

double inverse_price(double forward, double strike, double t, double sigma, bool is_call) noexcept {
  return black_price(forward, strike, t, sigma, is_call) / forward;
}

Greeks black_greeks(double forward, double strike, double t, double sigma, bool is_call) noexcept {
  Greeks g{};
  const double sign = is_call ? 1.0 : -1.0;
  const double root_t = std::sqrt(std::max(t, 0.0));
  const double s = sigma * root_t;
  g.price = black_price(forward, strike, t, sigma, is_call);
  g.coin_price = g.price / forward;
  if (!(s > 0.0)) {
    g.delta = sign * (forward - strike) > 0.0 ? sign : 0.0;
  } else {
    const double d1 = std::log(forward / strike) / s + 0.5 * s;
    const double d2 = d1 - s;
    const double pdf = norm_pdf(d1);
    g.delta = sign * norm_cdf(sign * d1);
    g.gamma = pdf / (forward * s);
    g.vega = forward * pdf * root_t;
    g.theta = -0.5 * forward * pdf * sigma / root_t;
    g.vanna = -pdf * d2 / sigma;
    g.volga = g.vega * d1 * d2 / sigma;
  }
  g.premium_delta = g.delta - g.coin_price;
  g.coin_delta = g.premium_delta / forward;
  g.coin_gamma = (g.gamma - 2.0 * g.coin_delta) / forward;
  g.coin_vega = g.vega / forward;
  return g;
}

// Safeguarded Halley iteration on a transform of the price that is close to linear in s:
//   lower  b < b(s_c):       f = (-ln b)^(-1/2)       since -ln b ~ x^2 / (2 s^2) as s -> 0
//   middle:                  f = b                    nearly linear at the money
//   upper  b > 0.8 b_max:    f = (-ln(1 - b/b_max))^(1/2)  since the gap decays like exp(-s^2/8)
// s_c = sqrt(2|x|) is the inflection point of b in s. Every step is kept inside a shrinking bracket.
double implied_total_vol(double coin_price, double forward, double strike, bool is_call, int* iterations) noexcept {
  if (iterations != nullptr) *iterations = 0;
  if (!(forward > 0.0) || !(strike > 0.0) || !std::isfinite(coin_price)) return kNaN;
  const double sign = is_call ? 1.0 : -1.0;
  const double moneyness = strike / forward;
  const double otm = coin_price - std::max(sign * (1.0 - moneyness), 0.0);
  const double x = -std::abs(std::log(moneyness));
  const double inv_root = std::sqrt(std::max(moneyness, 1.0 / moneyness));
  const OtmCall call{1.0 / inv_root, inv_root};
  const double b_max = call.root;
  const double beta = otm / std::sqrt(moneyness);
  if (!(beta > 0.0) || !(beta < b_max)) return kNaN;

  const double s_c = std::sqrt(2.0 * -x);
  // at the inflection point h = -t, so b_c = (b_max - exp(-x/2) erfc(sqrt(|x|))) / 2
  const double b_c = x < 0.0 ? call.price(-0.5 * s_c, 0.5 * s_c, density(0.5 * s_c, 0.5 * s_c)) : 0.0;
  const Branch branch = beta < b_c ? Branch::kLower : (beta > 0.8 * b_max ? Branch::kUpper : Branch::kMiddle);

  double lo = beta < b_c ? 0.0 : s_c;
  double hi = beta < b_c ? s_c : std::numeric_limits<double>::infinity();
  double target = beta;
  double s = s_c;
  if (branch == Branch::kLower) {
    target = 1.0 / std::sqrt(-std::log(beta));
    s = s_c * target * std::sqrt(-std::log(b_c));  // exact if f were linear through the origin
  } else if (branch == Branch::kMiddle) {
    // tangent at the inflection point; at the money this is the Brenner-Subrahmanyam guess
    s = s_c + (beta - b_c) / (kInvSqrt2Pi * std::exp(-0.5 * s_c * s_c * 0.5));
  } else {
    target = std::sqrt(-std::log1p(-beta / b_max));
    s = std::max(2.0 * std::numbers::sqrt2 * target, s_c * 1.0001);
  }

  constexpr int kMaxIter = 60;
  for (int i = 1; i <= kMaxIter; ++i) {
    if (iterations != nullptr) *iterations = i;
    const double h = x / s;
    const double t = 0.5 * s;
    const double e = density(h, t);
    const double vega = kInvSqrt2Pi * e;
    double f = 0.0;          // transform at s minus target
    double first = 0.0;      // d f / d s
    double curvature = 0.0;  // (d2 transform / d b2) / (d transform / d b) times the vega
    // vega / b and vega / gap stay moderate even where numerator and denominator are close to underflow
    if (branch == Branch::kLower) {
      const double b = call.price(h, t, e);
      const double l = -std::log(b);
      f = 1.0 / std::sqrt(l) - target;
      first = 0.5 / (l * std::sqrt(l)) * (vega / b);
      curvature = (1.5 / l - 1.0) * (vega / b);
    } else if (branch == Branch::kMiddle) {
      f = call.price(h, t, e) - target;
      first = vega;
    } else {
      const double gap = call.gap(h, t, e);
      const double m = -std::log(gap / b_max);
      f = std::sqrt(m) - target;
      first = 0.5 / std::sqrt(m) * (vega / gap);
      curvature = (1.0 - 0.5 / m) * (vega / gap);
    }
    if (f == 0.0) break;  // before the bracket update, which would otherwise exclude the root itself
    if (f > 0.0) {
      hi = std::min(hi, s);
    } else {
      lo = std::max(lo, s);
    }
    // a slope that overflowed would give a step of zero, which must not look like convergence: bisect instead
    const double newton = std::isfinite(first) ? -f / first : kNaN;
    const double ratio = curvature + (h * h / s - 0.25 * s);
    const double denom = 1.0 + 0.5 * newton * ratio;
    double next = s + (denom > 0.3 && std::isfinite(denom) ? newton / denom : newton);
    if (!(next >= lo && next <= hi)) next = std::isfinite(hi) ? 0.5 * (lo + hi) : 2.0 * s;
    const double step = std::abs(next - s);
    s = next;
    // cubic convergence: after a step below 1e-6 the remaining error is at rounding level
    if (step <= 1e-6 * s) break;
  }
  return s;
}

double implied_vol(double coin_price, double forward, double strike, double t, bool is_call) noexcept {
  if (!(t > 0.0)) return kNaN;
  return implied_total_vol(coin_price, forward, strike, is_call) / std::sqrt(t);
}

}  // namespace volsurf
