// Volatility surfaces fitted to one snapshot of quotes: flat, linear interpolation, SVI per expiry,
// SSVI, and SVI slices constrained to be free of butterfly and calendar arbitrage on a dense grid.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "volsurf/svi.hpp"

namespace volsurf {

/// One strike of one expiry. ``weight`` multiplies the squared volatility error.
struct Cell {
  double k;    ///< ln(K/F)
  double vol;  ///< implied volatility
  double weight;
};

/// Cells of one expiry in increasing k. Slices are passed in increasing maturity.
struct SliceInput {
  double t;
  std::span<const Cell> cells;
};

struct FitConfig {
  double huber = 0.01;       ///< pseudo-Huber scale: one volatility point
  double grid_width = 6.0;   ///< range of the penalties and of the calendar check, in units of sqrt(theta)
  int penalty_points = 41;   ///< grid used by the penalties
  double wing_width = 40.0;  ///< range of the final butterfly and spread check, same units
  int check_points = 577;    ///< points of each grid of the final check; all grids cover the fitted strikes
  double check_margin = 1e-4;  ///< required on the grid, so that nothing is hidden between its points
  double penalty = 30.0;     ///< weight of the hinge penalties
  double g_margin = 0.01;    ///< the butterfly penalty starts this far above g = 0
  double gap_margin = 0.001; ///< the calendar penalty starts at this gap in total variance over theta
  double repair_step = 0.05; ///< how fast a violating slice is moved towards SSVI
};

struct FitInfo {
  double cost = 0.0;
  int iterations = 0;
  bool converged = false;
};

/// SSVI across all expiries: theta[i] is non-decreasing and ``params.arbitrage_free()`` holds for
/// every parameter vector the optimiser can visit.
struct SsviFit {
  Ssvi params{};
  std::vector<double> theta;
  FitInfo info;
};

/// (1 - blend) * svi + blend * ssvi in total variance; blend = 0 unless the repair was needed.
struct ConstrainedSlice {
  Svi svi{};
  Svi fallback{};
  double blend = 0.0;

  [[nodiscard]] Jet jet(double k) const noexcept {
    const Jet a = svi.jet(k);
    if (blend == 0.0) return a;
    const Jet b = fallback.jet(k);
    const double u = 1.0 - blend;
    return {u * a.w + blend * b.w, u * a.d1 + blend * b.d1, u * a.d2 + blend * b.d2};
  }
};

struct SviFit {
  Svi svi{};
  FitInfo info;
};

/// Weighted median volatility.
double fit_flat(std::span<const Cell> cells);

/// Linear in total variance between strikes, constant volatility beyond the end strikes.
double linear_total_variance(double t, std::span<const Cell> cells, double k);

SsviFit fit_ssvi(std::span<const SliceInput> slices, const FitConfig& cfg = {});

/// SVI with admissibility bounds only (positive variance, b > 0, |rho| < 1) and |m|, s within 25 standard deviations.
SviFit fit_svi(const SliceInput& slice, const Svi& start, double theta, const FitConfig& cfg = {});

/// Smallest value over the check grid of three quantities that must not be negative. g >= 0 makes prices convex
/// in the strike, but on a finite grid that does not bound their slope, so spreads are checked as well.
struct GridCheck {
  double min_g;       ///< Durrleman's g (butterflies)
  double min_gap;     ///< total variance above the previous expiry over theta; infinity for the first expiry
  double min_spread;  ///< margin in -1 <= dC/dK <= 0, both sides divided by the density of d2 (vertical spreads)
};
/// Butterflies and spreads are checked on ``wings``, the calendar condition against ``previous`` on ``common``.
GridCheck check_slice(const ConstrainedSlice& slice, const ConstrainedSlice* previous, std::span<const double> wings,
                      std::span<const double> common, double theta);

struct ConstrainedFit {
  std::vector<ConstrainedSlice> slices;
  std::vector<GridCheck> checks;  ///< after the repair
  FitInfo info;
};

/// SVI slices fitted together with butterfly, calendar and wing-slope penalties, then checked and, where the
/// check fails, blended towards the SSVI fit until it passes. With every blend at 1 the surface is the SSVI
/// fit, which has no arbitrage at any strike, so the repair always ends. ``free`` holds the unconstrained SVI
/// fits, used as one of the two starting points.
ConstrainedFit fit_constrained(std::span<const SliceInput> slices, const SsviFit& ssvi, std::span<const Svi> free,
                               const FitConfig& cfg = {});

}  // namespace volsurf
