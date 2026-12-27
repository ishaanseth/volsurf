#include "volsurf/batch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "volsurf/black.hpp"
#include "volsurf/parallel.hpp"

namespace volsurf {
namespace {

constexpr std::size_t kGrain = 2048;

void check_columns(const OptionColumns& in, std::size_t extra, std::size_t out, std::size_t width) {
  const std::size_t n = in.size();
  if (in.strike.size() != n || in.t.size() != n || in.is_call.size() != n || extra != n || out != n * width) {
    throw std::invalid_argument("option columns must have the same length");
  }
}

void check_offsets(std::span<const std::int64_t> start, std::size_t total, const char* what) {
  if (start.empty() || start.front() != 0 || start.back() != static_cast<std::int64_t>(total)) {
    throw std::invalid_argument(what);
  }
  for (std::size_t i = 1; i < start.size(); ++i) {
    if (start[i] <= start[i - 1]) throw std::invalid_argument(what);
  }
}

void store(std::vector<double>& column, std::size_t row, const Svi& v) {
  const double values[] = {v.a, v.b, v.rho, v.m, v.s};
  std::copy(std::begin(values), std::end(values), column.begin() + static_cast<std::ptrdiff_t>(5 * row));
}

}  // namespace

void inverse_prices(const OptionColumns& in, std::span<const double> sigma, std::span<double> out, unsigned threads) {
  check_columns(in, sigma.size(), out.size(), 1);
  parallel_for(in.size(), kGrain, threads, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      out[i] = inverse_price(in.forward[i], in.strike[i], in.t[i], sigma[i], in.is_call[i] != 0);
    }
  });
}

void implied_vols(const OptionColumns& in, std::span<const double> coin_price, std::span<double> out,
                  unsigned threads) {
  check_columns(in, coin_price.size(), out.size(), 1);
  parallel_for(in.size(), kGrain, threads, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      out[i] = implied_vol(coin_price[i], in.forward[i], in.strike[i], in.t[i], in.is_call[i] != 0);
    }
  });
}

void greeks(const OptionColumns& in, std::span<const double> sigma, std::span<double> out, unsigned threads) {
  check_columns(in, sigma.size(), out.size(), 12);
  parallel_for(in.size(), kGrain, threads, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      const Greeks g = black_greeks(in.forward[i], in.strike[i], in.t[i], sigma[i], in.is_call[i] != 0);
      const double row[] = {g.price, g.delta,      g.gamma,      g.vega,       g.theta,     g.vanna,
                            g.volga, g.coin_price, g.coin_delta, g.coin_gamma, g.coin_vega, g.premium_delta};
      std::copy(std::begin(row), std::end(row), out.begin() + static_cast<std::ptrdiff_t>(12 * i));
    }
  });
}

SurfaceColumns fit_snapshots(const SnapshotColumns& in, const FitConfig& cfg, unsigned mask, unsigned threads) {
  const std::size_t n_slices = in.t.size();
  const std::size_t n_cells = in.k.size();
  if (in.vol.size() != n_cells || in.weight.size() != n_cells) {
    throw std::invalid_argument("cell columns must have the same length");
  }
  check_offsets(in.snap_start, n_slices, "snap_start must rise from 0 to the number of slices");
  check_offsets(in.cell_start, n_cells, "cell_start must rise from 0 to the number of cells");
  if (in.cell_start.size() != n_slices + 1) throw std::invalid_argument("cell_start needs one entry per slice plus one");

  const auto positive = [](double x) { return x > 0.0 && std::isfinite(x); };
  if (cfg.penalty_points < 2 || cfg.check_points < 2 || !positive(cfg.huber) || !positive(cfg.grid_width) ||
      !positive(cfg.wing_width) || !(cfg.check_margin >= 0.0) ||
      !positive(cfg.penalty) || !(cfg.g_margin >= 0.0) || !(cfg.gap_margin >= 0.0) || !(cfg.repair_step > 1e-6) ||
      !(cfg.repair_step <= 1.0)) {
    throw std::invalid_argument("invalid FitConfig: a grid, scale or repair step is out of range");
  }

  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  SurfaceColumns out;
  out.flat.assign(n_slices, nan);
  out.theta.assign(n_slices, nan);
  out.ssvi.assign(3 * n_slices, nan);
  out.ssvi_slice.assign(5 * n_slices, nan);
  out.free_svi.assign(5 * n_slices, nan);
  out.constrained.assign(5 * n_slices, nan);
  out.blend.assign(n_slices, nan);
  out.min_g.assign(n_slices, nan);
  out.min_gap.assign(n_slices, nan);
  out.min_spread.assign(n_slices, nan);
  out.iterations.assign(3 * n_slices, 0);
  out.converged.assign(3 * n_slices, 0);

  parallel_for(in.snap_start.size() - 1, 4, threads, [&](std::size_t begin, std::size_t end) {
    std::vector<Cell> cells;
    std::vector<SliceInput> slices;
    std::vector<Svi> free;
    for (std::size_t s = begin; s < end; ++s) {
      const auto first = static_cast<std::size_t>(in.snap_start[s]);
      const auto last = static_cast<std::size_t>(in.snap_start[s + 1]);
      const auto cell0 = static_cast<std::size_t>(in.cell_start[first]);
      const auto cell1 = static_cast<std::size_t>(in.cell_start[last]);
      cells.clear();
      for (std::size_t c = cell0; c < cell1; ++c) cells.push_back({in.k[c], in.vol[c], in.weight[c]});
      slices.clear();
      for (std::size_t i = first; i < last; ++i) {
        const auto a = static_cast<std::size_t>(in.cell_start[i]) - cell0;
        const auto b = static_cast<std::size_t>(in.cell_start[i + 1]) - cell0;
        slices.push_back({in.t[i], std::span<const Cell>(cells).subspan(a, b - a)});
      }
      const SsviFit ssvi = fit_ssvi(slices, cfg);
      free.clear();
      for (std::size_t j = 0; j < slices.size(); ++j) {
        const std::size_t i = first + j;
        const Svi start = ssvi.params.slice(ssvi.theta[j]);
        out.flat[i] = fit_flat(slices[j].cells);
        out.theta[i] = ssvi.theta[j];
        out.ssvi[3 * i] = ssvi.params.rho;
        out.ssvi[3 * i + 1] = ssvi.params.eta;
        out.ssvi[3 * i + 2] = ssvi.params.gamma;
        store(out.ssvi_slice, i, start);
        out.iterations[3 * i] = ssvi.info.iterations;
        out.converged[3 * i] = ssvi.info.converged ? 1 : 0;
        if (mask != 0U) {  // the constrained fit starts from the free one
          const SviFit f = fit_svi(slices[j], start, ssvi.theta[j], cfg);
          free.push_back(f.svi);
          store(out.free_svi, i, f.svi);
          out.iterations[3 * i + 1] = f.info.iterations;
          out.converged[3 * i + 1] = f.info.converged ? 1 : 0;
        }
      }
      if ((mask & kFitConstrained) != 0U) {
        const ConstrainedFit con = fit_constrained(slices, ssvi, free, cfg);
        for (std::size_t j = 0; j < con.slices.size(); ++j) {
          const std::size_t i = first + j;
          store(out.constrained, i, con.slices[j].svi);
          out.blend[i] = con.slices[j].blend;
          out.iterations[3 * i + 2] = con.info.iterations;
          out.converged[3 * i + 2] = con.info.converged ? 1 : 0;
          out.min_g[i] = con.checks[j].min_g;
          out.min_gap[i] = con.checks[j].min_gap;
          out.min_spread[i] = con.checks[j].min_spread;
        }
      }
    }
  });
  return out;
}

}  // namespace volsurf
