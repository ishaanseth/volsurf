// Python bindings. Arrays are checked and converted while holding the interpreter lock; the lock is
// released only around calls that touch raw memory owned by those arrays.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <span>
#include <stdexcept>
#include <string>

#include "volsurf/batch.hpp"
#include "volsurf/black.hpp"
#include "volsurf/heston.hpp"
#include "volsurf/surface.hpp"

namespace py = pybind11;
namespace vs = volsurf;

namespace {

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using Longs = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

template <class T, int F>
std::span<const T> view(const py::array_t<T, F>& a, const char* name) {
  if (a.ndim() != 1) throw std::invalid_argument(std::string(name) + " must be one-dimensional");
  return {a.data(), static_cast<std::size_t>(a.size())};
}

std::span<double> view_out(py::array_t<double>& a) { return {a.mutable_data(), static_cast<std::size_t>(a.size())}; }

template <class T>
py::array_t<T> to_array(const std::vector<T>& v, py::ssize_t width) {
  const auto n = static_cast<py::ssize_t>(v.size());
  py::array_t<T> out(width == 1 ? std::vector<py::ssize_t>{n} : std::vector<py::ssize_t>{n / width, width});
  std::copy(v.begin(), v.end(), out.mutable_data());
  return out;
}

using Kernel = void (*)(const vs::OptionColumns&, std::span<const double>, std::span<double>, unsigned);

py::array_t<double> run(Kernel kernel, py::ssize_t width, const Doubles& forward, const Doubles& strike,
                        const Doubles& t, const Doubles& x, const Bytes& is_call, unsigned threads) {
  const vs::OptionColumns in{view(forward, "forward"), view(strike, "strike"), view(t, "t"), view(is_call, "is_call")};
  const std::span<const double> values = view(x, "values");
  const auto n = static_cast<py::ssize_t>(in.size());
  py::array_t<double> out(width == 1 ? std::vector<py::ssize_t>{n} : std::vector<py::ssize_t>{n, width});
  const std::span<double> dst = view_out(out);
  {
    const py::gil_scoped_release release;
    kernel(in, values, dst, threads);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "C++ kernels: Black-76 and inverse options, implied volatility, Heston, SVI and SSVI surfaces";
  m.attr("GREEKS") = py::make_tuple("price", "delta", "gamma", "vega", "theta", "vanna", "volga", "coin_price",
                                    "coin_delta", "coin_gamma", "coin_vega", "premium_delta");

  m.def(
      "inverse_price",
      [](const Doubles& f, const Doubles& k, const Doubles& t, const Doubles& sigma, const Bytes& call, unsigned n) {
        return run(&vs::inverse_prices, 1, f, k, t, sigma, call, n);
      },
      py::arg("forward"), py::arg("strike"), py::arg("t"), py::arg("sigma"), py::arg("is_call"),
      py::arg("threads") = 1);
  m.def(
      "implied_vol",
      [](const Doubles& f, const Doubles& k, const Doubles& t, const Doubles& price, const Bytes& call, unsigned n) {
        return run(&vs::implied_vols, 1, f, k, t, price, call, n);
      },
      py::arg("forward"), py::arg("strike"), py::arg("t"), py::arg("coin_price"), py::arg("is_call"),
      py::arg("threads") = 1);
  m.def(
      "greeks",
      [](const Doubles& f, const Doubles& k, const Doubles& t, const Doubles& sigma, const Bytes& call, unsigned n) {
        return run(&vs::greeks, 12, f, k, t, sigma, call, n);
      },
      "One row per option; columns are listed in GREEKS.", py::arg("forward"), py::arg("strike"), py::arg("t"),
      py::arg("sigma"), py::arg("is_call"), py::arg("threads") = 1);

  py::class_<vs::HestonParams>(m, "HestonParams")
      .def(py::init([](double v0, double kappa, double vbar, double xi, double rho) {
             const vs::HestonParams p{v0, kappa, vbar, xi, rho};
             vs::validate(p);
             return p;
           }),
           py::arg("v0"), py::arg("kappa"), py::arg("vbar"), py::arg("xi"), py::arg("rho"))
      .def_readonly("v0", &vs::HestonParams::v0)
      .def_readonly("kappa", &vs::HestonParams::kappa)
      .def_readonly("vbar", &vs::HestonParams::vbar)
      .def_readonly("xi", &vs::HestonParams::xi)
      .def_readonly("rho", &vs::HestonParams::rho);
  m.def(
      "heston_price",
      [](const vs::HestonParams& p, double forward, const Doubles& strikes, double t, bool is_call) {
        const auto k = view(strikes, "strikes");
        py::array_t<double> out(static_cast<py::ssize_t>(k.size()));
        const auto dst = view_out(out);
        {
          const py::gil_scoped_release release;
          vs::heston_prices(p, forward, t, k, is_call, dst);
        }
        return out;
      },
      "Undiscounted USD prices on the forward.", py::arg("params"), py::arg("forward"), py::arg("strikes"),
      py::arg("t"), py::arg("is_call") = true);
  m.def(
      "heston_mc",
      [](const vs::HestonParams& p, double forward, double strike, double t, bool is_call, std::size_t pairs,
         std::size_t steps, std::uint64_t seed, unsigned threads) {
        vs::McResult r{};
        {
          const py::gil_scoped_release release;
          r = vs::heston_mc(p, forward, strike, t, is_call, pairs, steps, seed, threads);
        }
        return py::dict(py::arg("price") = r.price, py::arg("std_error") = r.std_error,
                        py::arg("forward_mean") = r.forward_mean, py::arg("forward_std_error") = r.forward_std_error);
      },
      py::arg("params"), py::arg("forward"), py::arg("strike"), py::arg("t"), py::arg("is_call") = true,
      py::arg("pairs") = 100000, py::arg("steps") = 100, py::arg("seed") = 1, py::arg("threads") = 0);

  py::class_<vs::FitConfig>(m, "FitConfig")
      .def(py::init<>())
      .def_readwrite("huber", &vs::FitConfig::huber)
      .def_readwrite("grid_width", &vs::FitConfig::grid_width)
      .def_readwrite("penalty_points", &vs::FitConfig::penalty_points)
      .def_readwrite("wing_width", &vs::FitConfig::wing_width)
      .def_readwrite("check_points", &vs::FitConfig::check_points)
      .def_readwrite("check_margin", &vs::FitConfig::check_margin)
      .def_readwrite("penalty", &vs::FitConfig::penalty)
      .def_readwrite("g_margin", &vs::FitConfig::g_margin)
      .def_readwrite("gap_margin", &vs::FitConfig::gap_margin)
      .def_readwrite("repair_step", &vs::FitConfig::repair_step);
  m.def(
      "fit_snapshots",
      [](const Longs& snap_start, const Longs& cell_start, const Doubles& t, const Doubles& k, const Doubles& vol,
         const Doubles& weight, const vs::FitConfig& cfg, bool free, bool constrained, unsigned threads) {
        const vs::SnapshotColumns in{view(snap_start, "snap_start"), view(cell_start, "cell_start"), view(t, "t"),
                                     view(k, "k"), view(vol, "vol"), view(weight, "weight")};
        const unsigned mask = (free ? unsigned{vs::kFitFree} : 0U) | (constrained ? unsigned{vs::kFitConstrained} : 0U);
        const vs::FitConfig config = cfg;
        vs::SurfaceColumns r;
        {
          const py::gil_scoped_release release;
          r = vs::fit_snapshots(in, config, mask, threads);
        }
        py::dict out;
        out["flat"] = to_array(r.flat, 1);
        out["theta"] = to_array(r.theta, 1);
        out["ssvi"] = to_array(r.ssvi, 3);
        out["ssvi_slice"] = to_array(r.ssvi_slice, 5);
        out["free_svi"] = to_array(r.free_svi, 5);
        out["constrained"] = to_array(r.constrained, 5);
        out["blend"] = to_array(r.blend, 1);
        out["min_g"] = to_array(r.min_g, 1);
        out["min_gap"] = to_array(r.min_gap, 1);
        out["min_spread"] = to_array(r.min_spread, 1);
        out["iterations"] = to_array(r.iterations, 3);
        out["converged"] = to_array(r.converged, 3);
        return out;
      },
      py::arg("snap_start"), py::arg("cell_start"), py::arg("t"), py::arg("k"), py::arg("vol"), py::arg("weight"),
      py::arg("config") = vs::FitConfig{}, py::arg("free") = true, py::arg("constrained") = true,
      py::arg("threads") = 1);
}
