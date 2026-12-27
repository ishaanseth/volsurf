// Dense Levenberg-Marquardt for small problems (a handful of parameters, tens of residuals).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace volsurf {

struct LmOptions {
  int max_iter = 100;
  double ftol = 1e-10;  ///< relative decrease of the cost
  double xtol = 1e-10;  ///< relative step length
};

struct LmResult {
  double cost = std::numeric_limits<double>::infinity();  ///< half the sum of squared residuals
  int iterations = 0;
  bool converged = false;
};

/// Pseudo-Huber loss written as a residual: 0.5 * out^2 = c^2 (sqrt(1 + (r/c)^2) - 1), so that robust
/// fitting stays a plain least-squares problem. ``slope`` receives d out / d r.
inline double robust_residual(double r, double c, double& slope) noexcept {
  const double u = r / c;
  const double q = std::sqrt(1.0 + u * u);
  // q - 1 = u^2 / (q + 1) avoids cancellation; out = r sqrt(2 / (q + 1))
  const double factor = std::sqrt(2.0 / (q + 1.0));
  slope = 1.0 / (q * factor);
  return r * factor;
}

/// Solves the symmetric positive definite system A x = b in place (Cholesky); false if not definite.
inline bool cholesky_solve(std::vector<double>& a, std::vector<double>& b, std::size_t n) noexcept {
  for (std::size_t j = 0; j < n; ++j) {
    double d = a[j * n + j];
    for (std::size_t k = 0; k < j; ++k) d -= a[j * n + k] * a[j * n + k];
    if (!(d > 0.0)) return false;
    const double root = std::sqrt(d);
    a[j * n + j] = root;
    for (std::size_t i = j + 1; i < n; ++i) {
      double v = a[i * n + j];
      for (std::size_t k = 0; k < j; ++k) v -= a[i * n + k] * a[j * n + k];
      a[i * n + j] = v / root;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = 0; k < i; ++k) b[i] -= a[i * n + k] * b[k];
    b[i] /= a[i * n + i];
  }
  for (std::size_t i = n; i-- > 0;) {
    for (std::size_t k = i + 1; k < n; ++k) b[i] -= a[k * n + i] * b[k];
    b[i] /= a[i * n + i];
  }
  return true;
}

/// Minimises 0.5 |r(p)|^2. ``fn(p, r, jac)`` fills the residuals and, when ``jac`` is not empty, the
/// row-major Jacobian (residuals x parameters). ``p`` is updated in place and never gets worse.
template <class Fn>
LmResult levenberg_marquardt(std::span<double> p, std::size_t residuals, Fn&& fn, const LmOptions& opt = {}) {
  const std::size_t n = p.size();
  std::vector<double> r(residuals), jac(residuals * n), trial_r(residuals), trial(n), normal(n * n), grad(n), damped,
      step;
  const auto half_square = [](const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) s += x * x;
    return 0.5 * s;
  };
  LmResult out;
  fn(std::span<const double>(p), std::span<double>(r), std::span<double>(jac));
  out.cost = half_square(r);
  if (!std::isfinite(out.cost)) return out;
  double lambda = 1e-3;
  double growth = 2.0;
  for (out.iterations = 1; out.iterations <= opt.max_iter; ++out.iterations) {
    std::fill(normal.begin(), normal.end(), 0.0);
    std::fill(grad.begin(), grad.end(), 0.0);
    for (std::size_t i = 0; i < residuals; ++i) {
      const double* row = &jac[i * n];
      for (std::size_t a = 0; a < n; ++a) {
        grad[a] -= row[a] * r[i];
        for (std::size_t b = 0; b <= a; ++b) normal[a * n + b] += row[a] * row[b];
      }
    }
    bool accepted = false;
    double gain = 0.0, step_size = 0.0, p_size = 0.0;
    for (int attempt = 0; attempt < 30 && !accepted; ++attempt) {
      damped = normal;
      step = grad;
      for (std::size_t a = 0; a < n; ++a) damped[a * n + a] += lambda * std::max(normal[a * n + a], 1e-12);
      bool ok = cholesky_solve(damped, step, n);
      double trial_cost = std::numeric_limits<double>::infinity();
      if (ok) {
        step_size = p_size = 0.0;
        double predicted = 0.0;
        for (std::size_t a = 0; a < n; ++a) {
          trial[a] = p[a] + step[a];
          step_size = std::max(step_size, std::abs(step[a]));
          p_size = std::max(p_size, std::abs(p[a]));
          predicted += 0.5 * step[a] * (lambda * std::max(normal[a * n + a], 1e-12) * step[a] + grad[a]);
        }
        fn(std::span<const double>(trial), std::span<double>(trial_r), std::span<double>());
        trial_cost = half_square(trial_r);
        if (std::isfinite(trial_cost) && trial_cost <= out.cost) {
          accepted = true;
          gain = out.cost - trial_cost;
          const double rho = predicted > 0.0 ? gain / predicted : 0.0;  // Nielsen's damping update
          lambda *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3.0));
          lambda = std::max(lambda, 1e-14);
          growth = 2.0;
          std::copy(trial.begin(), trial.end(), p.begin());
          out.cost = trial_cost;
        }
      }
      if (!accepted) {
        lambda *= growth;
        growth *= 2.0;
        if (ok && step_size <= opt.xtol * (p_size + opt.xtol)) break;
      }
    }
    if (!accepted || gain <= opt.ftol * (out.cost + 1e-300) || step_size <= opt.xtol * (p_size + opt.xtol)) {
      out.converged = true;
      return out;
    }
    fn(std::span<const double>(p), std::span<double>(r), std::span<double>(jac));
  }
  return out;
}

}  // namespace volsurf
