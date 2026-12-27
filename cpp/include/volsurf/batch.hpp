// Array versions of the pricing kernels and of the surface fits. Work is shared across threads over
// quotes or whole snapshots, never inside one fit, so results do not depend on the thread count.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "volsurf/surface.hpp"

namespace volsurf {

/// Equal-length columns describing options; ``is_call`` is 0 or 1.
struct OptionColumns {
  std::span<const double> forward, strike, t;
  std::span<const std::uint8_t> is_call;
  [[nodiscard]] std::size_t size() const noexcept { return forward.size(); }
};

void inverse_prices(const OptionColumns& in, std::span<const double> sigma, std::span<double> out, unsigned threads);
void implied_vols(const OptionColumns& in, std::span<const double> coin_price, std::span<double> out,
                  unsigned threads);
/// ``out`` holds the 12 members of Greeks per option, row by row.
void greeks(const OptionColumns& in, std::span<const double> sigma, std::span<double> out, unsigned threads);

/// Snapshots laid out as nested ranges: snapshot s owns slices [snap_start[s], snap_start[s+1]) and
/// slice i owns cells [cell_start[i], cell_start[i+1]).
struct SnapshotColumns {
  std::span<const std::int64_t> snap_start, cell_start;
  std::span<const double> t;           ///< one per slice
  std::span<const double> k, vol, weight;  ///< one per cell
};

enum FitMask : unsigned { kFitFree = 1U, kFitConstrained = 2U };

/// One row per slice.
struct SurfaceColumns {
  std::vector<double> flat;         ///< volatility
  std::vector<double> theta;        ///< SSVI at-the-money total variance
  std::vector<double> ssvi;         ///< rho, eta, gamma per slice (equal within a snapshot)
  std::vector<double> ssvi_slice;   ///< a, b, rho, m, s
  std::vector<double> free_svi;     ///< a, b, rho, m, s
  std::vector<double> constrained;  ///< a, b, rho, m, s before blending
  std::vector<double> blend;
  std::vector<double> min_g, min_gap, min_spread;  ///< final grid check of the constrained slices
  std::vector<std::int32_t> iterations;  ///< SSVI (snapshot total), free, constrained per slice
  std::vector<std::uint8_t> converged;   ///< the same three fits
};

/// Throws std::invalid_argument if the offsets are not consistent with the columns.
SurfaceColumns fit_snapshots(const SnapshotColumns& in, const FitConfig& cfg, unsigned mask, unsigned threads);

}  // namespace volsurf
