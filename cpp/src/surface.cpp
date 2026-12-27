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
constexpr double kReach = 25.0;  // bound on |m| and s, in at-the-money standard deviations
constexpr double kEtaFloor = 1e-4;  // keeps the SSVI slices finite when the smile is flat
constexpr double kLeeSlope = 1.99;  // Lee's bound on the slope of total variance is 2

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
// p = (ln w_min, ln b, atanh(rho / kRhoMax), atanh(m / reach), logit((s - s_min) / (reach - s_min))), where
// w_min = a + b s sqrt(1 - rho^2) is the lowest total variance of the slice. Every p is an admissible slice.
// Without the bounds on m and s a nearly parabolic smile sends s to infinity, where a and b s cancel.

struct SviCoordinates {
  double s_min, reach;

  explicit SviCoordinates(double root_theta) : s_min(0.01 * root_theta), reach(kReach * root_theta) {}

  [[nodiscard]] Svi decode(std::span<const double> p) const noexcept {
    const double b = std::exp(p[1]);
    const double rho = kRhoMax * std::tanh(p[2]);
    const double s = s_min + (reach - s_min) * logistic(p[4]);
    return {std::exp(p[0]) - b * s * std::sqrt(1.0 - rho * rho), b, rho, reach * std::tanh(p[3]), s};
  }
  [[nodiscard]] std::array<double, 5> encode(const Svi& v) const noexcept {
    const double rho = std::clamp(v.rho, -0.99, 0.99);
    const double w_min = v.a + v.b * v.s * std::sqrt(1.0 - rho * rho);
    const double u = std::clamp((v.s - s_min) / (reach - s_min), 1e-4, 0.9);
    return {std::log(std::max(w_min, 1e-12)), std::log(std::max(v.b, 1e-10)), std::atanh(rho / kRhoMax),
            std::atanh(std::clamp(v.m / reach, -0.9, 0.9)), std::log(u / (1.0 - u))};
  }
};

// Derivatives of (w, w', w'') with respect to the five coordinates at one strike.
struct SviJacobian {
  Jet value;
  std::array<Jet, 5> d;
};

SviJacobian svi_jacobian(const Svi& v, std::span<const double> p, const SviCoordinates& x, double k) noexcept {
  const double u = k - v.m;
  const double q = std::sqrt(u * u + v.s * v.s);
  const double q3 = q * q * q;
  const double q5 = q3 * q * q;
  const double c = std::sqrt(1.0 - v.rho * v.rho);
  const double th = v.rho / kRhoMax;
  const double drho = kRhoMax * (1.0 - th * th);
  const double dm = x.reach * (1.0 - v.m * v.m / (x.reach * x.reach));
  const double ds = (v.s - x.s_min) * (x.reach - v.s) / (x.reach - x.s_min);
  const double s2 = v.s * v.s;
  SviJacobian j{};
  j.value = v.jet(k);
  j.d[0] = {std::exp(p[0]), 0.0, 0.0};
  j.d[1] = {v.b * (v.rho * u + q - v.s * c), j.value.d1, j.value.d2};
  j.d[2] = {v.b * (u + v.s * v.rho / c) * drho, v.b * drho, 0.0};
  j.d[3] = {-j.value.d1 * dm, -j.value.d2 * dm, 3.0 * v.b * s2 * u / q5 * dm};
  j.d[4] = {v.b * (v.s / q - c) * ds, -v.b * u * v.s / q3 * ds, v.b * (2.0 * v.s / q3 - 3.0 * v.s * s2 / q5) * ds};
  return j;
}

using Row = std::array<double, 5>;

// Weighted pseudo-Huber error in volatility at one cell. The scale is applied before the weight, so a
// weight only changes a cell's importance.
double cell_residual(const Cell& c, double t, double huber, const SviJacobian& j, Row& d) noexcept {
  const double vol = std::sqrt(std::max(j.value.w, 1e-14) / t);
  const double root_weight = std::sqrt(c.weight);
  double slope = 1.0;
  const double r = root_weight * robust_residual((vol - c.vol) / huber, 1.0, slope);
  const double chain = root_weight * slope / (huber * 2.0 * vol * t);
  for (std::size_t a = 0; a < 5; ++a) d[a] = chain * j.d[a].w;
  return r;
}

// Starting points: the SSVI slice, and two symmetric hyperbolas with opposite skew.
std::array<Svi, 3> svi_starts(const Svi& ssvi, double theta) noexcept {
  const double root = std::sqrt(theta);
  const double c = std::sqrt(1.0 - 0.16);
  return {ssvi, Svi{0.5 * theta, 0.5 * root, -0.4, 0.0, root * c}, Svi{0.5 * theta, 0.5 * root, 0.4, 0.0, root * c}};
}

// Evenly spaced points that cover the constraint range of a slice and its strikes.
std::vector<double> slice_grid(double theta, std::span<const Cell> cells, double width, int points) {
  const double reach = width * std::sqrt(theta);
  const double lo = std::min(-reach, cells.front().k);
  const double hi = std::max(reach, cells.back().k);
  std::vector<double> grid(static_cast<std::size_t>(points));
  for (std::size_t i = 0; i < grid.size(); ++i) {
    grid[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(grid.size() - 1);
  }
  return grid;
}

// Points k = 2 sqrt(theta) sinh(u) with u evenly spaced: dense at the money, nearly geometric in the wings.
std::vector<double> wing_grid(double theta, std::span<const Cell> cells, double width, int points) {
  const double unit = 2.0 * std::sqrt(theta);
  const double reach = std::max(width * std::sqrt(theta), std::max(-cells.front().k, cells.back().k));
  const double last = std::asinh(reach / unit);
  std::vector<double> grid(static_cast<std::size_t>(points));
  for (std::size_t i = 0; i < grid.size(); ++i) {
    grid[i] = unit * std::sinh(last * (2.0 * static_cast<double>(i) / static_cast<double>(grid.size() - 1) - 1.0));
  }
  return grid;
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

// Coordinates: rho = kRhoMax tanh(p0); eta = 2 x / (1 + |rho|) with x = logistic(p1) kept above kEtaFloor; gamma = logistic(p2) / 2;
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
    double drho, dlog_eta;  // d rho / d p0 and d ln(eta) / d p1
  };
  const auto decode = [&](std::span<const double> p) {
    const double th = std::tanh(p[0]);
    const double rho = kRhoMax * th;
    const double u = logistic(p[1]);
    const double x = kEtaFloor + (1.0 - kEtaFloor) * u;
    double run = 0.0;
    for (std::size_t i = 0; i < n_slices; ++i) theta[i] = (run += std::exp(p[3 + i]));
    return Decoded{{rho, 2.0 * x / (1.0 + std::abs(rho)), 0.5 * logistic(p[2])},
                   kRhoMax * (1.0 - th * th), (1.0 - kEtaFloor) * u * (1.0 - u) / x};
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
          d[1] = chain * w_eta * eta * x.dlog_eta;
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
  const SviCoordinates coords(std::sqrt(theta));
  const auto cost = [&](std::span<const double> p, NormalEquations* eq) {
    const Svi v = coords.decode(p);
    double total = 0.0;
    Row d{};
    for (const Cell& c : slice.cells) {
      const double r = cell_residual(c, slice.t, cfg.huber, svi_jacobian(v, p, coords, c.k), d);
      total += 0.5 * r * r;
      if (eq != nullptr) eq->add(r, 0, d);
    }
    return total;
  };
  SviFit best{start, {std::numeric_limits<double>::infinity(), 0, false}};
  int iterations = 0;
  for (const Svi& s0 : svi_starts(start, theta)) {
    Row p = coords.encode(s0);
    const LmResult res = minimise(std::span<double>(p), cost);
    iterations += res.iterations;
    if (res.cost < best.info.cost) best = {coords.decode(p), {res.cost, 0, res.converged}};
  }
  best.info.iterations = iterations;
  return best;
}

GridCheck check_slice(const ConstrainedSlice& slice, const ConstrainedSlice* previous, std::span<const double> wings,
                      std::span<const double> common, double theta) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  GridCheck out{inf, inf, inf};
  for (const double k : wings) {
    const Jet j = slice.jet(k);
    out.min_g = std::min(out.min_g, j.w > 0.0 ? durrleman_g(k, j) : -1.0);
    out.min_spread = std::min(out.min_spread, j.w > 0.0 ? spread_margin(k, j) : -1.0);
  }
  if (previous == nullptr) return out;
  for (const double k : common) out.min_gap = std::min(out.min_gap, (slice.jet(k).w - previous->jet(k).w) / theta);
  return out;
}

// All slices are fitted together: the calendar penalty couples neighbours, and a slice fitted alone could
// push the next one away from its own quotes. The parameters of slice i are p[5 i], ..., p[5 i + 4].
ConstrainedFit fit_constrained(std::span<const SliceInput> slices, const SsviFit& ssvi, std::span<const Svi> free,
                               const FitConfig& cfg) {
  const std::size_t n = slices.size();
  if (ssvi.theta.size() != n || free.size() != n) throw std::invalid_argument("one SSVI and one SVI slice per expiry");
  std::vector<SviCoordinates> coords;
  std::vector<std::vector<double>> grid;
  ConstrainedFit out;
  out.slices.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    check_cells(slices[i].cells);
    coords.emplace_back(std::sqrt(ssvi.theta[i]));
    grid.push_back(slice_grid(ssvi.theta[i], slices[i].cells, cfg.grid_width, cfg.penalty_points));
    out.slices[i].fallback = ssvi.params.slice(ssvi.theta[i]);
  }

  std::vector<Svi> v(n);
  const auto cost = [&](std::span<const double> p, NormalEquations* eq) {
    double total = 0.0;
    const auto add = [&](double r, std::size_t first, std::span<const double> d) {
      total += 0.5 * r * r;
      if (eq != nullptr) eq->add(r, first, d);
    };
    for (std::size_t i = 0; i < n; ++i) v[i] = coords[i].decode(p.subspan(5 * i, 5));
    for (std::size_t i = 0; i < n; ++i) {
      const auto pi = p.subspan(5 * i, 5);
      Row d{};
      for (const Cell& c : slices[i].cells) {
        const double r = cell_residual(c, slices[i].t, cfg.huber, svi_jacobian(v[i], pi, coords[i], c.k), d);
        add(r, 5 * i, d);
      }
      for (const double k : grid[i]) {  // butterfly
        const Jet w = v[i].jet(k);
        const double g = durrleman_g(k, w);
        if (g >= cfg.g_margin) continue;
        const SviJacobian j = svi_jacobian(v[i], pi, coords[i], k);
        const double q = 1.0 - 0.5 * k * w.d1 / w.w;
        const double g_w = (q * k * w.d1 + 0.25 * w.d1 * w.d1) / (w.w * w.w);
        const double g_1 = -q * k / w.w - 0.5 * w.d1 * (1.0 / w.w + 0.25);
        for (std::size_t a = 0; a < 5; ++a) {
          d[a] = cfg.penalty * (g_w * j.d[a].w + g_1 * j.d[a].d1 + 0.5 * j.d[a].d2);
        }
        add(cfg.penalty * (g - cfg.g_margin), 5 * i, d);
      }
      const double slope = v[i].b * (1.0 + std::abs(v[i].rho));
      if (slope > kLeeSlope) {
        const double th = v[i].rho / kRhoMax;
        d = {0.0, cfg.penalty * slope,
             cfg.penalty * v[i].b * (v[i].rho >= 0.0 ? 1.0 : -1.0) * kRhoMax * (1.0 - th * th), 0.0, 0.0};
        add(cfg.penalty * (slope - kLeeSlope), 5 * i, d);
      }
      if (i == 0) continue;
      const auto before = p.subspan(5 * (i - 1), 5);
      const double scale = cfg.penalty / ssvi.theta[i];
      for (const std::size_t source : {i - 1, i}) {  // calendar, on the grids of both expiries
        for (const double k : grid[source]) {
          const double gap = v[i].w(k) - v[i - 1].w(k) - cfg.gap_margin * ssvi.theta[i];
          if (gap >= 0.0) continue;
          const SviJacobian lo = svi_jacobian(v[i - 1], before, coords[i - 1], k);
          const SviJacobian hi = svi_jacobian(v[i], pi, coords[i], k);
          std::array<double, 10> both{};
          for (std::size_t a = 0; a < 5; ++a) {
            both[a] = -scale * lo.d[a].w;
            both[5 + a] = scale * hi.d[a].w;
          }
          add(scale * gap, 5 * (i - 1), both);
        }
      }
    }
    return total;
  };

  // Two starts: the SSVI surface, which satisfies every constraint, and the free SVI fits.
  out.info.cost = std::numeric_limits<double>::infinity();
  int iterations = 0;
  for (const bool from_free : {false, true}) {
    std::vector<double> p(5 * n);
    for (std::size_t i = 0; i < n; ++i) {
      const Row x = coords[i].encode(from_free ? free[i] : out.slices[i].fallback);
      std::copy(x.begin(), x.end(), p.begin() + static_cast<std::ptrdiff_t>(5 * i));
    }
    const LmResult res = minimise(std::span<double>(p), cost);
    iterations += res.iterations;
    if (res.cost < out.info.cost) {
      out.info = {res.cost, 0, res.converged};
      for (std::size_t i = 0; i < n; ++i) out.slices[i].svi = coords[i].decode(std::span<const double>(p).subspan(5 * i, 5));
    }
  }
  if (!std::isfinite(out.info.cost)) throw std::runtime_error("constrained SVI fit failed to evaluate");
  out.info.iterations = iterations;

  // Penalties reduce violations but guarantee nothing; the repair does, on the grids below.
  std::vector<std::vector<double>> wings(n), common(n);
  for (std::size_t i = 0; i < n; ++i) {
    wings[i] = wing_grid(ssvi.theta[i], slices[i].cells, cfg.wing_width, cfg.check_points);
    if (i == 0) continue;
    for (const std::size_t j : {i - 1, i}) {
      const auto part = slice_grid(ssvi.theta[j], slices[j].cells, cfg.grid_width, cfg.check_points);
      common[i].insert(common[i].end(), part.begin(), part.end());
    }
  }
  const auto check = [&](std::size_t i) {
    return check_slice(out.slices[i], i == 0 ? nullptr : &out.slices[i - 1], wings[i], common[i], ssvi.theta[i]);
  };
  const auto raise = [&](ConstrainedSlice& s) { s.blend = std::min(1.0, s.blend + cfg.repair_step); };
  const auto rounds = static_cast<int>(std::ceil(1.0 / cfg.repair_step) + 1.0) * static_cast<int>(n) + 1;
  for (int round = 0; round < rounds; ++round) {
    bool clean = true;
    for (std::size_t i = 0; i < n; ++i) {
      const GridCheck c = check(i);
      // the margin fades out with the blend, because SSVI needs none and may have no room for one
      const double margin = cfg.check_margin * (1.0 - out.slices[i].blend);
      const double margin_gap = cfg.check_margin * (1.0 - (i == 0 ? 1.0 : std::min(out.slices[i].blend, out.slices[i - 1].blend)));
      if ((c.min_g < margin || c.min_spread < margin) && out.slices[i].blend < 1.0) {
        raise(out.slices[i]);
        clean = false;
      }
      if (c.min_gap < margin_gap && (out.slices[i].blend < 1.0 || out.slices[i - 1].blend < 1.0)) {
        raise(out.slices[i]);
        raise(out.slices[i - 1]);
        clean = false;
      }
    }
    if (clean) break;
  }
  for (std::size_t i = 0; i < n; ++i) out.checks.push_back(check(i));
  return out;
}

}  // namespace volsurf
