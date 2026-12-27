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
  int max_iter = 200;
  double ftol = 1e-8;   ///< relative decrease of the cost
  double xtol = 1e-10;  ///< relative step length
  double max_step = 3.0;  ///< longer steps are refused: parameters are logs and logits, so 3 is already far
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
  const double q = std::hypot(1.0, u);  // u * u could overflow and turn a huge residual into zero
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

/// Normal equations of a least-squares problem, filled one residual at a time. A residual that depends
/// on few parameters adds only their products, so block-structured problems stay cheap.
class NormalEquations {
 public:
  explicit NormalEquations(std::size_t n) : n_(n), matrix_(n * n), gradient_(n) {}

  void reset() noexcept {
    std::fill(matrix_.begin(), matrix_.end(), 0.0);
    std::fill(gradient_.begin(), gradient_.end(), 0.0);
  }
  /// Residual ``r`` whose derivatives are ``d`` for parameters first, first + 1, ... and zero elsewhere.
  void add(double r, std::size_t first, std::span<const double> d) noexcept {
    for (std::size_t a = 0; a < d.size(); ++a) {
      gradient_[first + a] -= d[a] * r;
      double* row = &matrix_[(first + a) * n_ + first];
      for (std::size_t b = 0; b <= a; ++b) row[b] += d[a] * d[b];
    }
  }
  [[nodiscard]] const std::vector<double>& matrix() const noexcept { return matrix_; }
  [[nodiscard]] const std::vector<double>& gradient() const noexcept { return gradient_; }

 private:
  std::size_t n_;
  std::vector<double> matrix_, gradient_;  // lower triangle of J'J, and -J'r
};

/// Minimises 0.5 |r(p)|^2. ``fn(p, eq)`` returns that cost and, when ``eq`` is not null, adds every
/// residual to it (already reset). ``p`` is updated in place and never gets worse.
template <class Fn>
LmResult minimise(std::span<double> p, Fn&& fn, const LmOptions& opt = {}) {
  const std::size_t n = p.size();
  std::vector<double> trial(n), damped, step;
  NormalEquations eq(n);
  LmResult out;
  out.cost = fn(std::span<const double>(p), &eq);
  if (!std::isfinite(out.cost)) return out;
  double lambda = 1e-3;
  double growth = 2.0;
  for (out.iterations = 1; out.iterations <= opt.max_iter; ++out.iterations) {
    const std::vector<double>& normal = eq.matrix();
    const std::vector<double>& grad = eq.gradient();
    bool accepted = false;
    double gain = 0.0, step_size = std::numeric_limits<double>::infinity(), p_size = 0.0;
    for (int attempt = 0; attempt < 30 && !accepted; ++attempt) {
      damped = normal;
      step = grad;
      for (std::size_t a = 0; a < n; ++a) damped[a * n + a] += lambda * std::max(normal[a * n + a], 1e-12);
      const bool ok = cholesky_solve(damped, step, n);
      if (ok) {
        step_size = p_size = 0.0;
        double predicted = 0.0;
        for (std::size_t a = 0; a < n; ++a) {
          trial[a] = p[a] + step[a];
          step_size = std::max(step_size, std::abs(step[a]));
          p_size = std::max(p_size, std::abs(p[a]));
          predicted += 0.5 * step[a] * (lambda * std::max(normal[a * n + a], 1e-12) * step[a] + grad[a]);
        }
        const double trial_cost =
            step_size <= opt.max_step ? fn(std::span<const double>(trial), nullptr) : std::numeric_limits<double>::infinity();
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
    const bool small_step = step_size <= opt.xtol * (p_size + opt.xtol);
    if (!accepted || small_step || gain <= opt.ftol * (out.cost + 1e-300)) {
      out.converged = accepted || small_step;  // otherwise no step could be computed at all
      return out;
    }
    eq.reset();
    fn(std::span<const double>(p), &eq);
  }
  return out;
}

/// The same for a dense problem: ``fn(p, r, jac)`` fills the residuals and, when ``jac`` is not empty,
/// the row-major Jacobian (residuals x parameters).
template <class Fn>
LmResult levenberg_marquardt(std::span<double> p, std::size_t residuals, Fn&& fn, const LmOptions& opt = {}) {
  const std::size_t n = p.size();
  std::vector<double> r(residuals), jac(residuals * n);
  return minimise(
      p,
      [&](std::span<const double> x, NormalEquations* eq) {
        fn(x, std::span<double>(r), eq != nullptr ? std::span<double>(jac) : std::span<double>());
        double cost = 0.0;
        for (std::size_t i = 0; i < residuals; ++i) {
          cost += 0.5 * r[i] * r[i];
          if (eq != nullptr) eq->add(r[i], 0, std::span<const double>(jac).subspan(i * n, n));
        }
        return cost;
      },
      opt);
}

}  // namespace volsurf
