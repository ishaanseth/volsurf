#include "volsurf/surface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "volsurf/lm.hpp"

namespace volsurf {
namespace {

constexpr double kRhoMax = 0.999;
constexpr double kLeeSlope = 1.99;  // Lee's bound on the slope of total variance is 2
constexpr std::array<double, 9> kPriorZ{-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0};

double logistic(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

void check_cells(std::span<const Cell> cells) {
  if (cells.empty()) throw std::invalid_argument("a slice needs at least one cell");
  for (std::size_t i = 0; i < cells.size(); ++i) {
    if (!std::isfinite(cells[i].k) || !(cells[i].vol > 0.0) || !(cells[i].weight > 0.0)) {
      throw std::invalid_argument("cells need finite k and positive volatility and weight");
    }
    if (i > 0 && !(cells[i].k > cells[i - 1].k)) throw std::invalid_argument("cells must be in increasing k");
  }
}

// ---------------------------------------------------------------- SVI in unconstrained coordinates
//
// p = (ln w_min, ln b, atanh(rho / kRhoMax), m, ln(s - s_min)), where w_min = a + b s sqrt(1 - rho^2)
// is the lowest total variance of the slice. Every p is an admissible slice.

struct SviCoordinates {
  double s_min;

  [[nodiscard]] Svi decode(std::span<const double> p) const noexcept {
    const double b = std::exp(p[1]);
    const double rho = kRhoMax * std::tanh(p[2]);
    const double s = s_min + std::exp(p[4]);
    return {std::exp(p[0]) - b * s * std::sqrt(1.0 - rho * rho), b, rho, p[3], s};
  }
  [[nodiscard]] std::array<double, 5> encode(const Svi& v) const noexcept {
    const double rho = std::clamp(v.rho, -0.99, 0.99);
    const double w_min = v.a + v.b * v.s * std::sqrt(1.0 - rho * rho);
    return {std::log(std::max(w_min, 1e-12)), std::log(std::max(v.b, 1e-10)), std::atanh(rho / kRhoMax), v.m,
            std::log(std::max(v.s - s_min, 0.05 * s_min))};
  }
};

// Derivatives of (w, w', w'') with respect to the five coordinates at one strike.
struct SviJacobian {
  Jet value;
  std::array<Jet, 5> d;
};

SviJacobian svi_jacobian(const Svi& v, std::span<const double> p, double s_min, double k) noexcept {
  const double u = k - v.m;
  const double q = std::sqrt(u * u + v.s * v.s);
  const double q3 = q * q * q;
  const double q5 = q3 * q * q;
  const double c = std::sqrt(1.0 - v.rho * v.rho);
  const double th = v.rho / kRhoMax;
  const double drho = kRhoMax * (1.0 - th * th);
  const double ds = v.s - s_min;
  const double s2 = v.s * v.s;
  SviJacobian j{};
  j.value = v.jet(k);
  j.d[0] = {std::exp(p[0]), 0.0, 0.0};
  j.d[1] = {v.b * (v.rho * u + q - v.s * c), j.value.d1, j.value.d2};
  j.d[2] = {v.b * (u + v.s * v.rho / c) * drho, v.b * drho, 0.0};
  j.d[3] = {-j.value.d1, -j.value.d2, 3.0 * v.b * s2 * u / q5};
  j.d[4] = {v.b * (v.s / q - c) * ds, -v.b * u * v.s / q3 * ds, v.b * (2.0 * v.s / q3 - 3.0 * v.s * s2 / q5) * ds};
  return j;
}

struct Constraints {
  const Svi* prior = nullptr;                 // SSVI slice, or null for an unconstrained fit
  const ConstrainedSlice* previous = nullptr;  // shorter expiry, or null
};

SviFit fit_svi_impl(const SliceInput& in, const Svi& start, double theta, const Constraints& con,
                    const FitConfig& cfg) {
  const double root_theta = std::sqrt(theta);
  const SviCoordinates coords{0.01 * root_theta};
  const std::size_t n_cells = in.cells.size();
  const bool constrained = con.prior != nullptr;
  const auto n_grid = constrained ? static_cast<std::size_t>(cfg.penalty_points) : std::size_t{0};
  const std::size_t n_prior = constrained ? kPriorZ.size() : 0;
  const std::size_t n_calendar = con.previous != nullptr ? n_grid : 0;
  const std::size_t n_res = n_cells + n_prior + n_grid + n_calendar + (constrained ? 1 : 0);

  std::vector<double> grid(n_grid), floor_w(n_calendar);
  for (std::size_t i = 0; i < n_grid; ++i) {
    grid[i] = cfg.grid_width * root_theta * (2.0 * static_cast<double>(i) / static_cast<double>(n_grid - 1) - 1.0);
  }
  for (std::size_t i = 0; i < n_calendar; ++i) floor_w[i] = con.previous->jet(grid[i]).w;
  std::array<double, kPriorZ.size()> prior_vol{};
  for (std::size_t i = 0; i < n_prior; ++i) {
    prior_vol[i] = std::sqrt(con.prior->w(kPriorZ[i] * root_theta) / in.t);
  }

  const auto residuals = [&](std::span<const double> p, std::span<double> r, std::span<double> jac) {
    const Svi v = coords.decode(p);
    const bool want = !jac.empty();
    std::size_t row = 0;
    const auto put = [&](double value, const std::array<double, 5>& d) {
      r[row] = value;
      if (want) std::copy(d.begin(), d.end(), jac.begin() + static_cast<std::ptrdiff_t>(5 * row));
      ++row;
    };
    const auto vol_row = [&](double k, double target, double scale, double huber) {
      const SviJacobian j = svi_jacobian(v, p, coords.s_min, k);
      const double vol = std::sqrt(std::max(j.value.w, 1e-14) / in.t);
      double slope = 1.0;
      double value = (vol - target) * scale;
      if (huber > 0.0) value = robust_residual(value, huber, slope);
      const double chain = slope * scale / (2.0 * vol * in.t);
      std::array<double, 5> d{};
      for (std::size_t a = 0; a < 5; ++a) d[a] = chain * j.d[a].w;
      put(value, d);
    };
    // The Huber scale is applied before the weight, so a weight only changes a cell's importance.
    for (const Cell& c : in.cells) {
      vol_row(c.k, c.vol, 1.0 / cfg.huber, 1.0);
      const double w = std::sqrt(c.weight);
      r[row - 1] *= w;
      if (want) {
        for (std::size_t a = 0; a < 5; ++a) jac[5 * (row - 1) + a] *= w;
      }
    }
    for (std::size_t i = 0; i < n_prior; ++i) {
      vol_row(kPriorZ[i] * root_theta, prior_vol[i], 1.0 / cfg.prior_sd, 0.0);
    }
    for (std::size_t i = 0; i < n_grid; ++i) {
      const double k = grid[i];
      const SviJacobian j = svi_jacobian(v, p, coords.s_min, k);
      const Jet& w = j.value;
      const double g = durrleman_g(k, w);
      std::array<double, 5> d{};
      double value = 0.0;
      if (g < cfg.g_margin) {
        value = cfg.penalty * (g - cfg.g_margin);
        const double q = 1.0 - 0.5 * k * w.d1 / w.w;
        const double g_w = (q * k * w.d1 + 0.25 * w.d1 * w.d1) / (w.w * w.w);
        const double g_1 = -q * k / w.w - 0.5 * w.d1 * (1.0 / w.w + 0.25);
        for (std::size_t a = 0; a < 5; ++a) {
          d[a] = cfg.penalty * (g_w * j.d[a].w + g_1 * j.d[a].d1 + 0.5 * j.d[a].d2);
        }
      }
      put(value, d);
      if (n_calendar > 0) {
        const double gap = (w.w - floor_w[i]) / theta;
        std::array<double, 5> dc{};
        const bool active = gap < 1e-3;
        if (active) {
          for (std::size_t a = 0; a < 5; ++a) dc[a] = cfg.penalty * j.d[a].w / theta;
        }
        put(active ? cfg.penalty * (gap - 1e-3) : 0.0, dc);
      }
    }
    if (constrained) {
      const double slope = v.b * (1.0 + std::abs(v.rho));
      std::array<double, 5> d{};
      const bool active = slope > kLeeSlope;
      if (active) {
        const double th = v.rho / kRhoMax;
        d[1] = cfg.penalty * slope;
        d[2] = cfg.penalty * v.b * (v.rho >= 0.0 ? 1.0 : -1.0) * kRhoMax * (1.0 - th * th);
      }
      put(active ? cfg.penalty * (slope - kLeeSlope) : 0.0, d);
    }
  };

  // The same three starts for the free and the constrained fit: the SSVI slice, and two symmetric
  // hyperbolas with opposite skew.
  const double c = std::sqrt(1.0 - 0.16);
  const std::array<Svi, 3> starts{start, Svi{0.5 * theta, 0.5 * root_theta, -0.4, 0.0, root_theta * c},
                                  Svi{0.5 * theta, 0.5 * root_theta, 0.4, 0.0, root_theta * c}};
  SviFit best;
  best.info.cost = std::numeric_limits<double>::infinity();
  best.svi = start;
  for (const Svi& s0 : starts) {
    std::array<double, 5> p = coords.encode(s0);
    const LmResult res = levenberg_marquardt(std::span<double>(p), n_res, residuals);
    const int total = best.info.iterations + res.iterations;
    if (res.cost < best.info.cost) best = {coords.decode(p), {res.cost, total, res.converged}};
    best.info.iterations = total;
  }
  return best;
}

double at_the_money_vol(std::span<const Cell> cells) {
  // Volatility at k = 0 by linear interpolation, or at the nearest strike.
  if (cells.front().k >= 0.0) return cells.front().vol;
  if (cells.back().k <= 0.0) return cells.back().vol;
  std::size_t i = 1;
  while (cells[i].k < 0.0) ++i;
  const double u = -cells[i - 1].k / (cells[i].k - cells[i - 1].k);
  return (1.0 - u) * cells[i - 1].vol + u * cells[i].vol;
}

}  // namespace

double fit_flat(std::span<const Cell> cells) {
  check_cells(cells);
  std::vector<std::pair<double, double>> v;
  v.reserve(cells.size());
  double total = 0.0;
  for (const Cell& c : cells) {
    v.emplace_back(c.vol, c.weight);
    total += c.weight;
  }
  std::sort(v.begin(), v.end());
  double run = 0.0;
  for (const auto& [vol, weight] : v) {
    run += weight;
    if (run >= 0.5 * total) return vol;
  }
  return v.back().first;
}

double linear_total_variance(double t, std::span<const Cell> cells, double k) {
  if (k <= cells.front().k) return cells.front().vol * cells.front().vol * t;
  if (k >= cells.back().k) return cells.back().vol * cells.back().vol * t;
  const auto hi = std::upper_bound(cells.begin(), cells.end(), k, [](double x, const Cell& c) { return x < c.k; });
  const auto lo = hi - 1;
  const double u = (k - lo->k) / (hi->k - lo->k);
  return t * ((1.0 - u) * lo->vol * lo->vol + u * hi->vol * hi->vol);
}

// Coordinates: rho = kRhoMax tanh(p0); eta = 2 logistic(p1) / (1 + |rho|); gamma = logistic(p2) / 2;
// theta_0 = exp(p3), theta_i = theta_(i-1) + exp(p_(3+i)). Every point satisfies the no-arbitrage
// conditions, so no penalty is needed.
SsviFit fit_ssvi(std::span<const SliceInput> slices, const FitConfig& cfg) {
  if (slices.empty()) throw std::invalid_argument("SSVI needs at least one slice");
  const std::size_t n_slices = slices.size();
  std::size_t n_res = 0;
  for (std::size_t i = 0; i < n_slices; ++i) {
    check_cells(slices[i].cells);
    if (!(slices[i].t > 0.0) || (i > 0 && !(slices[i].t > slices[i - 1].t))) {
      throw std::invalid_argument("slices need positive, increasing maturities");
    }
    n_res += slices[i].cells.size();
  }
  const std::size_t n = 3 + n_slices;
  std::vector<double> theta(n_slices);

  struct Decoded {
    Ssvi params;
    double drho, sigma1;
  };
  const auto decode = [&](std::span<const double> p) {
    const double th = std::tanh(p[0]);
    const double rho = kRhoMax * th;
    const double sigma1 = logistic(p[1]);
    double run = 0.0;
    for (std::size_t i = 0; i < n_slices; ++i) theta[i] = (run += std::exp(p[3 + i]));
    return Decoded{{rho, 2.0 * sigma1 / (1.0 + std::abs(rho)), 0.5 * logistic(p[2])},
                   kRhoMax * (1.0 - th * th), sigma1};
  };
  const auto residuals = [&](std::span<const double> p, std::span<double> r, std::span<double> jac) {
    const Decoded x = decode(p);
    const auto& [rho, eta, gamma] = x.params;
    std::size_t row = 0;
    for (std::size_t i = 0; i < n_slices; ++i) {
      const double th = theta[i];
      const double f = x.params.phi(th);
      for (const Cell& c : slices[i].cells) {
        const double y = f * c.k;
        const double q = std::sqrt((y + rho) * (y + rho) + 1.0 - rho * rho);
        const double w = 0.5 * th * (1.0 + rho * y + q);
        const double vol = std::sqrt(std::max(w, 1e-14) / slices[i].t);
        const double root_weight = std::sqrt(c.weight);
        double slope = 1.0;
        r[row] = root_weight * robust_residual((vol - c.vol) / cfg.huber, 1.0, slope);
        if (!jac.empty()) {
          const double chain = root_weight * slope / (cfg.huber * 2.0 * vol * slices[i].t);
          const double w_f = 0.5 * th * c.k * (rho + (y + rho) / q);
          const double w_rho = 0.5 * th * y * (1.0 + 1.0 / q);
          const double w_eta = w_f * f / eta;
          const double w_theta = w / th + w_f * f * (-gamma / th + (gamma - 1.0) / (1.0 + th));
          double* d = &jac[row * n];
          std::fill(d, d + n, 0.0);
          const double sign = rho >= 0.0 ? 1.0 : -1.0;
          d[0] = chain * (w_rho - w_eta * eta * sign / (1.0 + std::abs(rho))) * x.drho;
          d[1] = chain * w_eta * eta * (1.0 - x.sigma1);
          d[2] = chain * w_f * f * (std::log1p(th) - std::log(th)) * gamma * (1.0 - 2.0 * gamma);
          for (std::size_t a = 0; a <= i; ++a) d[3 + a] = chain * w_theta * std::exp(p[3 + a]);
        }
        ++row;
      }
    }
  };

  std::vector<double> start(n);
  double previous = 0.0;
  for (std::size_t i = 0; i < n_slices; ++i) {
    const double vol = at_the_money_vol(slices[i].cells);
    const double target = std::max(vol * vol * slices[i].t, previous * 1.0001);
    start[3 + i] = std::log(std::max(target - previous, 1e-10));
    previous = target;
  }
  SsviFit best;
  best.info.cost = std::numeric_limits<double>::infinity();
  for (const double rho0 : {-0.3, 0.3}) {
    std::vector<double> p = start;
    p[0] = std::atanh(rho0 / kRhoMax);
    p[1] = 0.5;
    p[2] = 1.0;
    const LmResult res = levenberg_marquardt(std::span<double>(p), n_res, residuals);
    const int total = best.info.iterations + res.iterations;
    if (res.cost < best.info.cost) {
      best.params = decode(p).params;
      best.theta = theta;
      best.info = {res.cost, total, res.converged};
    }
    best.info.iterations = total;
  }
  if (!std::isfinite(best.info.cost)) throw std::runtime_error("SSVI fit failed to evaluate");
  return best;
}

SviFit fit_svi(const SliceInput& slice, const Svi& start, double theta, const FitConfig& cfg) {
  check_cells(slice.cells);
  return fit_svi_impl(slice, start, theta, {}, cfg);
}

GridCheck check_slice(const ConstrainedSlice& slice, const ConstrainedSlice* previous, double theta,
                      const FitConfig& cfg) {
  GridCheck out{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
  const double reach = cfg.grid_width * std::sqrt(theta);
  for (int i = 0; i < cfg.check_points; ++i) {
    const double k = reach * (2.0 * i / (cfg.check_points - 1) - 1.0);
    const Jet j = slice.jet(k);
    out.min_g = std::min(out.min_g, j.w > 0.0 ? durrleman_g(k, j) : -1.0);
    if (previous != nullptr) out.min_gap = std::min(out.min_gap, (j.w - previous->jet(k).w) / theta);
  }
  return out;
}

std::vector<ConstrainedSlice> fit_constrained(std::span<const SliceInput> slices, const SsviFit& ssvi,
                                              const FitConfig& cfg) {
  const std::size_t n = slices.size();
  if (ssvi.theta.size() != n) throw std::invalid_argument("the SSVI fit has a different number of slices");
  std::vector<ConstrainedSlice> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    check_cells(slices[i].cells);
    out[i].fallback = ssvi.params.slice(ssvi.theta[i]);
    const SviFit f = fit_svi_impl(slices[i], out[i].fallback, ssvi.theta[i],
                                  {&out[i].fallback, i > 0 ? &out[i - 1] : nullptr}, cfg);
    out[i].svi = f.svi;
    out[i].info = f.info;
  }
  // Penalties reduce violations but guarantee nothing; the repair does.
  const auto raise = [&](ConstrainedSlice& s) { s.blend = std::min(1.0, s.blend + cfg.repair_step); };
  const auto rounds = static_cast<int>(std::ceil(1.0 / cfg.repair_step) + 1.0) * static_cast<int>(n) + 1;
  for (int round = 0; round < rounds; ++round) {
    bool clean = true;
    for (std::size_t i = 0; i < n; ++i) {
      const ConstrainedSlice* previous = i > 0 ? &out[i - 1] : nullptr;
      const GridCheck c = check_slice(out[i], previous, ssvi.theta[i], cfg);
      if (c.min_g < 0.0 && out[i].blend < 1.0) {
        raise(out[i]);
        clean = false;
      }
      if (c.min_gap < 0.0 && (out[i].blend < 1.0 || out[i - 1].blend < 1.0)) {
        raise(out[i]);
        raise(out[i - 1]);
        clean = false;
      }
    }
    if (clean) break;
  }
  return out;
}

}  // namespace volsurf
