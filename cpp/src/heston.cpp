#include "volsurf/heston.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "volsurf/black.hpp"
#include "volsurf/parallel.hpp"

namespace volsurf {
namespace {

using Complex = std::complex<double>;

// 16-point Gauss-Legendre rule on [-1, 1] (positive half).
constexpr std::array<double, 8> kGlX{0.0950125098376374402, 0.2816035507792589132, 0.4580167776572273863,
                                     0.6178762444026437484, 0.7554044083550030339, 0.8656312023878317439,
                                     0.9445750230732325761, 0.9894009349916499326};
constexpr std::array<double, 8> kGlW{0.1894506104550684963, 0.1826034150449235889, 0.1691565193950025382,
                                     0.1495959888165767321, 0.1246289712555338720, 0.0951585116824927848,
                                     0.0622535239386478929, 0.0271524594117540949};

// log(1 + z) without losing digits for small z.
Complex log1p(Complex z) {
  const double x = z.real(), y = z.imag();
  return {0.5 * std::log1p(x * (2.0 + x) + y * y), std::atan2(y, 1.0 + x)};
}

// ln E[exp(i z ln(F_T/F))] in the form that keeps the complex logarithm on its principal branch for
// all maturities ("formulation 2" of Albrecher, Mayer, Schoutens and Tistaert, 2007).
Complex log_cf(const HestonParams& p, double t, Complex z) {
  const Complex i{0.0, 1.0};
  const double xi2 = p.xi * p.xi;
  const Complex beta = p.kappa - p.rho * p.xi * i * z;
  const Complex d = std::sqrt(beta * beta + xi2 * (i * z + z * z));
  // (beta - d) loses digits when d is close to beta, so use (beta^2 - d^2) / (beta + d) instead
  const Complex minus = -xi2 * (i * z + z * z) / (beta + d);
  const Complex g = minus / (beta + d);
  const Complex e = std::exp(-d * t);
  // (1 - g e) / (1 - g) = 1 + g (1 - e) / (1 - g); g is of order xi^2, which the division by xi^2 undoes
  const Complex c = p.kappa * p.vbar / xi2 * (minus * t - 2.0 * log1p(g * (1.0 - e) / (1.0 - g)));
  const Complex dd = minus / xi2 * (1.0 - e) / (1.0 - g * e);
  return c + dd * p.v0;
}

}  // namespace

void validate(const HestonParams& p) {
  if (!(p.v0 >= 0.0) || !(p.vbar >= 0.0) || !(p.kappa > 0.0) || !(p.xi > 0.0) || !(std::abs(p.rho) < 1.0)) {
    throw std::invalid_argument("Heston parameters need v0, vbar >= 0, kappa, xi > 0 and |rho| < 1");
  }
}

// Lewis's formula on the line Im z = -1/2, with a Black control variate (Andersen and Piterbarg):
//
//   C = C_Black(s) + sqrt(F K)/pi * int_0^inf Re[exp(-i u k) (phi_B - phi_H)(u - i/2)] / (u^2 + 1/4) du
//
// with k = ln(K/F). The Black variance matches the expected integrated variance, so the integrand
// starts at a small value and the integral is only a correction.
void heston_prices(const HestonParams& p, double forward, double t, std::span<const double> strikes, bool is_call,
                   std::span<double> out) {
  validate(p);
  if (!(forward > 0.0) || !(t >= 0.0)) throw std::invalid_argument("forward must be positive and t non-negative");
  if (out.size() != strikes.size()) throw std::invalid_argument("strikes and out must have the same length");
  const double sign = is_call ? 1.0 : -1.0;
  const double decay = -std::expm1(-p.kappa * t) / p.kappa;
  const double w = p.vbar * (t - decay) + p.v0 * decay;  // E[int_0^t v ds]
  if (!(w > 0.0)) {
    for (std::size_t j = 0; j < strikes.size(); ++j) out[j] = std::max(sign * (forward - strikes[j]), 0.0);
    return;
  }
  const auto difference = [&](double u) {
    const Complex heston = std::exp(log_cf(p, t, Complex{u, -0.5}));
    const double black = std::exp(-0.5 * w * (u * u + 0.25));
    return (black - heston) / (u * u + 0.25);
  };
  // truncate where both characteristic functions are negligible; the envelope is monotone out there
  double u_max = 8.0 / std::sqrt(w);
  while (std::abs(difference(u_max)) > 1e-17 && u_max < 1e6) u_max *= 1.4;

  double k_max = 0.0;
  for (const double strike : strikes) {
    if (!(strike > 0.0)) throw std::invalid_argument("strikes must be positive");
    k_max = std::max(k_max, std::abs(std::log(strike / forward)));
  }
  // At most half an oscillation of exp(-iuk) per panel, and panels that shrink towards u = 0, where
  // the integrand varies on the scale of 1/2 because of the 1/(u^2 + 1/4) factor.
  constexpr double kMaxPanels = 1e5;
  if (u_max * k_max > kMaxPanels * std::numbers::pi) {
    throw std::invalid_argument("strike too many standard deviations from the forward");
  }
  std::vector<double> edges{0.0};
  double width = 0.25;
  const double widest = std::min(std::numbers::pi / std::max(k_max, 1e-3), std::max(0.5, u_max / 24.0));
  while (edges.back() < u_max) {
    edges.push_back(std::min(u_max, edges.back() + std::min(width, widest)));
    width *= 1.35;
  }
  std::vector<double> nodes;
  std::vector<Complex> values;
  nodes.reserve(16 * edges.size());
  values.reserve(16 * edges.size());
  for (std::size_t e = 0; e + 1 < edges.size(); ++e) {
    const double mid = 0.5 * (edges[e] + edges[e + 1]);
    const double half = 0.5 * (edges[e + 1] - edges[e]);
    for (std::size_t q = 0; q < kGlX.size(); ++q) {
      for (const double side : {-1.0, 1.0}) {
        const double u = mid + side * half * kGlX[q];
        nodes.push_back(u);
        values.push_back(half * kGlW[q] * difference(u));
      }
    }
  }
  for (std::size_t j = 0; j < strikes.size(); ++j) {
    const double k = std::log(strikes[j] / forward);
    double sum = 0.0;
    for (std::size_t n = 0; n < nodes.size(); ++n) {
      const double angle = nodes[n] * k;
      sum += values[n].real() * std::cos(angle) + values[n].imag() * std::sin(angle);
    }
    const double correction = std::sqrt(forward * strikes[j]) / std::numbers::pi * sum;
    const double price = black_price(forward, strikes[j], 1.0, std::sqrt(w), is_call) + correction;
    out[j] = std::max(price, std::max(sign * (forward - strikes[j]), 0.0));
  }
}

double heston_price(const HestonParams& p, double forward, double strike, double t, bool is_call) {
  double out = 0.0;
  heston_prices(p, forward, t, {&strike, 1}, is_call, {&out, 1});
  return out;
}

namespace {

// xoshiro256++ (Blackman and Vigna) seeded with splitmix64, one independent stream per chunk.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) noexcept {
    for (auto& s : state_) {
      seed += 0x9e3779b97f4a7c15ULL;
      std::uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      s = z ^ (z >> 31);
    }
  }
  /// Uniform on the open interval (0, 1).
  double uniform() noexcept { return (static_cast<double>(next() >> 11) + 0.5) * 0x1.0p-53; }
  /// Two independent standard normals (Box-Muller).
  std::array<double, 2> normals() noexcept {
    const double r = std::sqrt(-2.0 * std::log(uniform()));
    const double a = 2.0 * std::numbers::pi * uniform();
    return {r * std::cos(a), r * std::sin(a)};
  }

 private:
  static std::uint64_t rotl(std::uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }
  std::uint64_t next() noexcept {
    const std::uint64_t result = rotl(state_[0] + state_[3], 23) + state_[0];
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
  }
  std::array<std::uint64_t, 4> state_{};
};

struct Moments {
  double sum = 0.0, square = 0.0, forward = 0.0, forward_square = 0.0;
};

}  // namespace

McResult heston_mc(const HestonParams& p, double forward, double strike, double t, bool is_call, std::size_t pairs,
                   std::size_t steps, std::uint64_t seed, unsigned threads) {
  validate(p);
  if (pairs < 2 || steps == 0) throw std::invalid_argument("need at least 2 pairs and 1 step");
  if (!(forward > 0.0) || !(t >= 0.0) || !std::isfinite(t)) {
    throw std::invalid_argument("forward must be positive and t finite and non-negative");
  }
  if (t == 0.0 || (p.v0 == 0.0 && p.vbar == 0.0)) {  // nothing is random
    return {std::max(is_call ? forward - strike : strike - forward, 0.0), 0.0, forward, 0.0};
  }
  // Andersen (2008), "Simple and efficient simulation of the Heston stochastic volatility model".
  const double dt = t / static_cast<double>(steps);
  const double e = std::exp(-p.kappa * dt);
  const double c1 = p.xi * p.xi * e * (1.0 - e) / p.kappa;
  const double c2 = p.vbar * p.xi * p.xi * (1.0 - e) * (1.0 - e) / (2.0 * p.kappa);
  const double drift = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5);  // gamma1 = gamma2 = 1/2
  const double k2 = drift + p.rho / p.xi;
  const double k3 = 0.5 * dt * (1.0 - p.rho * p.rho);
  const double a_mart = k2 + 0.5 * k3;
  const double sign = is_call ? 1.0 : -1.0;
  constexpr double kPsiSwitch = 1.5;

  const auto step = [&](double& x, double& v, double z_v, double u, double z_x) {
    const double m = p.vbar + (v - p.vbar) * e;
    const double psi = (v * c1 + c2) / (m * m);
    double next = 0.0;
    double log_m = 0.0;  // ln E[exp(a_mart * v_next) | v], used to make F an exact martingale
    if (psi <= kPsiSwitch) {
      const double r = 2.0 / psi;
      const double b2 = r - 1.0 + std::sqrt(r) * std::sqrt(r - 1.0);
      const double a = m / (1.0 + b2);
      const double root = std::sqrt(b2) + z_v;
      next = a * root * root;
      const double q = 1.0 - 2.0 * a_mart * a;
      log_m = a_mart * b2 * a / q - 0.5 * std::log(q);
    } else {
      const double prob = (psi - 1.0) / (psi + 1.0);
      const double beta = (1.0 - prob) / m;
      next = u <= prob ? 0.0 : std::log((1.0 - prob) / (1.0 - u)) / beta;
      log_m = std::log(prob + beta * (1.0 - prob) / (beta - a_mart));
    }
    x += -log_m - 0.5 * k3 * v + k2 * next + std::sqrt(k3 * (v + next)) * z_x;
    v = next;
  };

  constexpr std::size_t kChunk = 4096;
  const std::size_t chunks = (pairs + kChunk - 1) / kChunk;
  std::vector<Moments> parts(chunks);
  parallel_for(chunks, 1, threads, [&](std::size_t begin, std::size_t end) {
    for (std::size_t c = begin; c < end; ++c) {
      Rng rng(seed + 0x632be59bd9b4e019ULL * (c + 1));
      Moments acc;
      const std::size_t n = std::min(kChunk, pairs - c * kChunk);
      for (std::size_t i = 0; i < n; ++i) {
        double x1 = 0.0, x2 = 0.0, v1 = p.v0, v2 = p.v0;
        for (std::size_t s = 0; s < steps; ++s) {
          const auto z = rng.normals();
          const double u = rng.uniform();
          step(x1, v1, z[0], u, z[1]);
          step(x2, v2, -z[0], 1.0 - u, -z[1]);
        }
        const double f1 = forward * std::exp(x1), f2 = forward * std::exp(x2);
        const double payoff = 0.5 * (std::max(sign * (f1 - strike), 0.0) + std::max(sign * (f2 - strike), 0.0));
        const double mean_f = 0.5 * (f1 + f2);
        acc.sum += payoff;
        acc.square += payoff * payoff;
        acc.forward += mean_f;
        acc.forward_square += mean_f * mean_f;
      }
      parts[c] = acc;
    }
  });
  Moments total;
  for (const Moments& m : parts) {
    total.sum += m.sum;
    total.square += m.square;
    total.forward += m.forward;
    total.forward_square += m.forward_square;
  }
  const auto n = static_cast<double>(pairs);
  const auto error = [n](double sum, double square) {
    const double mean = sum / n;
    return std::sqrt(std::max(0.0, square / n - mean * mean) / (n - 1.0));
  };
  return {total.sum / n, error(total.sum, total.square), total.forward / n,
          error(total.forward, total.forward_square)};
}

}  // namespace volsurf
