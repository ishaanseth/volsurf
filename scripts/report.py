"""Draws the figures and fills README.md and FACTS.md from results/*.json. No number in them is typed by hand:
docs/*.in.md hold the text with {{name}} where a number goes, and this script fills them in.

    python scripts/report.py           write docs/*.png, README.md and FACTS.md
    python scripts/report.py --check   fail if a page does not match the results
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, GREY, BAND = "#257de0", "#8a8a8a", "#efefef"
NAMES = {
    "flat": "Flat",
    "linear": "Linear interpolation",
    "svi": "SVI",
    "ssvi": "SSVI",
    "constrained": "Constrained SVI",
    "mark": "Deribit mark (sees the order book)",
    "pchip": "PCHIP",
    "akima": "Akima",
}
ORDER = ("flat", "ssvi", "linear", "svi", "constrained")
CURVES = ("pchip", "akima")  # added after the holdout was scored
SHOWN = ("flat", "ssvi", "linear", *CURVES, "svi", "constrained")
PERIODS = ("development", "rehearsal", "holdout")


def load(name: str) -> dict[str, Any]:
    path = RESULTS / f"{name}.json"
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}


def figure_q1(r: dict[str, Any], later: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    q = r["q1"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, width_ratios=(1.5, 1))
    rows = range(len(SHOWN))
    left.axvspan(q["noise"]["mae_low_by_day"], q["noise"]["mae_high_by_day"], color=BAND, lw=0, zorder=0)
    left.text(
        sum(q["noise"][k] for k in ("mae_low_by_day", "mae_high_by_day")) / 2,
        len(SHOWN) - 0.42,
        "noise of\none trade ",
        ha="right",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    mark = q["inside_vol"]["mark"]["estimate"]
    left.axvline(mark, color=AXIS, lw=1.2, zorder=1)
    left.annotate("Deribit's mark", (mark, -0.45), (5, 0), textcoords="offset points", fontsize=8, color=MUTED)
    for y, m in zip(rows, SHOWN, strict=True):
        source = later if m in CURVES else q
        v = source["inside_vol"][m]
        c = BLUE if m == r["entrant"] else GREY
        left.plot([v["lo"], v["hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
        hollow = {"mfc": "white", "mec": c} if m in CURVES else {"mfc": c, "mec": "white"}
        left.plot(v["estimate"], y, "o", ms=8, mew=1.5, **hollow)
        left.annotate(
            f"{v['estimate']:.2f}", (v["hi"], y), (8, 0), textcoords="offset points", va="center", fontsize=9, color=INK
        )
        a = source["arbitrage"][m]["traded_any"]
        right.barh(y, a, height=0.42, **({"color": "white", "ec": c, "lw": 1.5} if m in CURVES else {"color": c}))
        right.annotate(percent(a), (a, y), (5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    left.text(
        1.35,
        SHOWN.index("pchip") + 0.5,
        "hollow: added after the\nholdout was scored",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    left.set_yticks(list(rows), [NAMES[m] for m in SHOWN], color=INK)
    left.set_xlim(0, None)
    left.set_ylim(-0.6, len(SHOWN) + 0.15)
    right.set_xlim(0, 100)
    left.set_xlabel("Mean absolute error on held-out strikes, volatility points", color=MUTED)
    right.set_xlabel("Smiles with arbitrage between traded strikes, %", color=MUTED)
    finish(fig, (left, right), path)


def figure_q2(results: dict[str, dict[str, Any]], controls: dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    rows: list[tuple[str, dict[str, Any], str]] = []
    for rule, label in (("P2", "Minimum variance"), ("smile", "Smile delta")):
        for p in PERIODS:
            if p in results:
                r = results[p]["q2"][rule]
                rows.append((f"{label}, {p}", r, BLUE if p == "holdout" else GREY))
    rows.append(("Test world: constant volatility", controls["hedging"]["constant"], GREY))
    rows.append(("Test world: planted effect", controls["hedging"]["leverage"], GREY))
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(rows) + 1.1))
    ax.axvline(0, color=AXIS, lw=1.2)
    for y, (_, v, c) in enumerate(reversed(rows)):
        ax.plot([100 * v["lo"], 100 * v["hi"]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(100 * v["estimate"], y, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.annotate(
            f"{100 * v['estimate']:+.1f}%",
            (100 * v["hi"], y),
            (8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.margins(x=0.08)
    ax.set_xlabel("Reduction in hedging-error variance against the Black delta, after costs, %", color=MUTED)
    finish(fig, (ax,), path)


def finish(fig: Any, axes: tuple[Any, ...], path: Path) -> None:
    import matplotlib.pyplot as plt

    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        for label in ax.get_yticklabels():
            label.set_color(INK)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def percent(x: float) -> str:
    """A share: '0' only when it is exactly zero."""
    return "0" if x == 0 else "<0.1%" if x < 0.05 else f"{x:.1f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    align = ["---", *["---:"] * (len(header) - 1)]
    return "\n".join("| " + " | ".join(x) + " |" for x in (header, align, *rows))


def span(v: dict[str, Any], scale: float = 1.0, digits: int = 1, unit: str = "") -> str:
    """'estimate (lo to hi)'."""
    a, b, c = (scale * v[k] for k in ("estimate", "lo", "hi"))
    return f"{a:.{digits}f}{unit} ({b:.{digits}f} to {c:.{digits}f})"


def signed(v: dict[str, Any]) -> str:
    """A difference in points, '+estimate (lo to hi)'."""
    return f"{v['estimate']:+.3f} ({v['lo']:.3f} to {v['hi']:.3f})"


def values(results: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Everything the README may use, already formatted."""
    v: dict[str, str] = {}
    data, fwd, bench, ctl = (load(n) for n in ("data_summary", "forward_check", "benchmark", "controls"))
    v["trades"] = f"{data['completeness']['trades']:,}"
    v["trades_scored"] = f"{sum(r['q1']['trades_scored'] for r in results.values()):,}"
    v["instruments"] = f"{data['completeness']['instruments']:,}"
    v["missing"] = str(data["completeness"]["missing"])
    v["fwd_median"], v["fwd_p95"] = (f"{fwd['all'][k]:.1f}" for k in ("median_abs_bp", "p95_abs_bp"))
    v["fwd_index"] = f"{fwd['index_instead_of_forward']['median_abs_bp']:.0f}"
    v["control_error"] = f"{ctl['synthetic_surface']['error_without_noise'][results['development']['entrant']]:.3f}"
    v["control_constant"] = span(ctl["hedging"]["constant"], 100, 0, "%")
    v["control_planted"] = span(ctl["hedging"]["leverage"], 100, 0, "%")
    if "holdout" in results:
        ends = [dt.date.fromisoformat(results["holdout"][k]) for k in ("first_day", "last_day")]
        v["holdout_dates"] = " to ".join(d.strftime("%d %B %Y").lstrip("0") for d in ends)
    if extra := load("diagnostics"):
        top, sim = extra["largest_day"], extra["simulated_interval"]
        v["crash_fall"], v["crash_share"] = (
            f"{-100 * top['change']:.0f}%",
            f"{100 * top['share_of_squared_error']:.0f}%",
        )
        v["crash_from"], v["crash_to"] = f"{top['price_at_entry']:,.0f}", f"{top['price_at_exit']:,.0f}"
        v["crash_day"] = dt.date.fromisoformat(top["day"]).strftime("%d %B %Y").lstrip("0")
        for name, key in (("null", "no_effect"), ("dev", "development_days"), ("holdout", "holdout_days")):
            v[f"cover_{name}"] = f"{sim[f'coverage_{key}']:.0f}%"
        v["crash_curvature"] = f"{100 * top['curvature_share']:.0f}%"
        planned, wider = (load("heston")[x] for x in ("planned", "wider_bounds"))
        for name, d in (
            ("diff", planned["differences_inside"]["heston_minus_ssvi"]),
            ("diff3", planned["heston_minus_ssvi_from_3_days"]),
            ("wider_diff", wider["differences_inside"]["heston_minus_ssvi"]),
        ):
            v[f"heston.{name}"] = signed(d)
        v["heston.days"] = str(planned["days"])
        for name in ("kappa", "xi"):
            v[f"heston.{name}_change"] = f"{planned['median_daily_change'][name]:.0f}%"
        v["heston.kappa_bound"] = f"{planned['at_bound_by_parameter']['kappa']:.0f}%"
        names = {"heston": "Heston", "ssvi": "SSVI", "constrained": "Constrained SVI"}
        v["heston_table"] = table(
            [
                "Error, vol points",
                "All",
                *(f"{b['days_to_expiry'][0]:.0f}-{b['days_to_expiry'][1]:.0f} days" for b in planned["by_expiry"]),
            ],
            [
                [label, f"{planned['inside_vol'][m]['estimate']:.3f}", *(f"{b[m]:.2f}" for b in planned["by_expiry"])]
                for m, label in names.items()
            ],
        )
        v["power_23"], v["power_27"] = (f"{sim['power'][g]:.0f}%" for g in ("23%", "27%"))
    for p, r in results.items():
        q, h = r["q1"], r["q2"]
        e = r["entrant"]
        for m in (*ORDER, "mark"):
            for where in ("inside", "all", "outside"):
                v[f"{p}.{where}.{m}"] = f"{q[f'{where}_vol'][m]['estimate']:.3f}"
            v[f"{p}.next.{m}"] = f"{q['next_hour_inside'][m]['estimate']:.3f}"
            v[f"{p}.btc.{m}"] = f"{1e4 * q['inside_coin'][m]['estimate']:.2f}"
            v[f"{p}.rmse.{m}"] = f"{q['inside_rmse'][m]:.2f}"
            if m != "mark":
                a = q["arbitrage"][m]
                v[f"{p}.arb.{m}"], v[f"{p}.wide.{m}"], v[f"{p}.material.{m}"] = (
                    percent(a[k]) for k in ("traded_any", "wide_any", "material")
                )
        lin = q["inside_vol"]["linear"]["estimate"]
        v[f"{p}.P1"] = span(q["P1"], 1, 3)
        v[f"{p}.P1_cut"] = f"{-100 * q['P1']['estimate'] / lin:.0f}%"
        v[f"{p}.vs_svi"] = span(q["differences_inside"][f"{e}_minus_svi"], 1, 3)
        v[f"{p}.vs_svi_all"] = span(q["differences_all"][f"{e}_minus_svi"], 1, 3)
        v[f"{p}.noise"] = f"{q['noise']['mae_low_by_day']:.2f} to {q['noise']['mae_high_by_day']:.2f}"
        for m in ("svi", e):
            v[f"{p}.converged.{m}"] = f"{q['fits']['converged'][m]:.0f}%"
        v[f"{p}.trades_scored"], v[f"{p}.strikes_inside"] = f"{q['trades_scored']:,}", f"{q['strikes_inside']:,}"
        v[f"{p}.snapshots"], v[f"{p}.slices"] = f"{q['snapshots']:,}", f"{q['slices_tested']:,}"
        v[f"{p}.not_invertible"] = str(q["not_invertible"])
        v[f"{p}.blended"] = f"{q['fits']['blended_share']:.1f}%"
        v[f"{p}.P2"] = span(h["P2"], 100, 1, "%")
        v[f"{p}.P2_without"] = f"{100 * h['influence']['G_without_it']:.1f}%"
        v[f"{p}.top5"] = f"{100 * h['influence']['top5_share']:.0f}%"
        v[f"{p}.smile"] = span(h["smile"], 100, 1, "%")
        v[f"{p}.P2_widened"] = span(h["P2_widened"], 100, 1, "%")
        v[f"{p}.claim"] = h["claim"]
        for name, g in (("range", h["P2"]), ("wide", h["P2_widened"])):
            v[f"{p}.G_{name}"] = f"{100 * g['lo']:.0f}% to {100 * g['hi']:.0f}%"
        side = [
            f"{100 * abs(h['P2'][k]):.0f}% {'lower' if h['P2'][k] > 0 else 'higher'}" for k in ("estimate", "hi", "lo")
        ]
        v[f"{p}.G_side"], v[f"{p}.G_sides"] = side[0], f"{side[1]} to {side[2]}"
        v[f"{p}.ssvi_diff"] = signed(q["differences_inside"]["ssvi_minus_linear"])
        later = load("baselines")[p]
        for m in (*CURVES, "linear_vol"):
            for name, where in (("inside", "inside_vol"), ("outside", "outside_vol"), ("next", "next_hour_inside")):
                v[f"{p}.{name}.{m}"] = f"{later[where][m]['estimate']:.3f}"
            v[f"{p}.btc.{m}"] = f"{1e4 * later['inside_coin'][m]['estimate']:.2f}"
            for name, key in (("arb", "traded_any"), ("wide", "wide_any"), ("material", "material")):
                v[f"{p}.{name}.{m}"] = percent(later["arbitrage"][m][key])
            gap, error = later["differences_inside"], later["inside_vol"][m]["estimate"]
            ours, linear = -gap[f"{e}_minus_{m}"]["estimate"], gap[f"linear_minus_{m}"]["estimate"]
            v[f"{p}.vs_{m}"], v[f"{p}.linear_vs_{m}"] = (signed(gap[f"{x}_minus_{m}"]) for x in (e, "linear"))
            v[f"{p}.{m}_size"] = "{:.3f} ({:.3f} to {:.3f})".format(
                *(-gap[f"{e}_minus_{m}"][k] for k in ("estimate", "hi", "lo"))
            )
            v[f"{p}.largest.{m}"] = f"{later['largest_error_inside'][m]:,.0f}"
            v[f"{p}.{m}_cut"] = f"{100 * ours / error:.0f}%"
            v[f"{p}.{m}_share"] = f"{100 * linear / (linear + ours):.0f}%"  # of the lead over linear interpolation
        rest = later["akima_without_its_worst_strike"]
        v[f"{p}.akima_rest"] = f"{rest['error']:.3f}"
        v[f"{p}.vs_akima_rest"] = signed(rest["differences_inside"][f"{e}_minus_akima"])
        v[f"{p}.strikes_scored"] = f"{q['strikes_scored']:,}"
        v[f"{p}.smiles"] = f"{q['slices_tested'] // 5:,}"
        n = (dt.date.fromisoformat(r["last_day"]) - dt.date.fromisoformat(r["first_day"])).days + 1
        v[f"{p}.days"], v[f"{p}.all_days"] = str(q["days"]), str(n)
        v[f"{p}.scheduled"] = f"{6 * n:,}"
        v[f"{p}.smile_share"] = f"{h['smile']['pairs_share']:.0f}%"
        v[f"{p}.wide_count"] = f"{q['arbitrage'][e]['wide_any'] * q['slices_tested'] / 100:.0f}"
        v[f"{p}.P1_size"] = "{:.3f} points (97.5% interval {:.3f} to {:.3f})".format(
            *(-q["P1"][k] for k in ("estimate", "hi", "lo"))
        )
        v[f"{p}.ssvi_loss"] = f"{q['differences_inside']['ssvi_minus_linear']['estimate']:.3f}"
        v[f"{p}.same_path"] = f"{100 * h['same_path']['G']['estimate']:.1f}%"
        v[f"{p}.beyond_path"] = span(h["same_path"]["real_minus_constant_log_ratio"], 1, 3)
        v[f"{p}.top_day"] = h["influence"]["day"]
        v[f"{p}.daily"] = "{:.3f} ({:.3f} to {:.3f})".format(
            *(h["influence"][f"mean_daily_log_ratio{x}"] for x in ("", "_lo", "_hi"))
        )
        v[f"{p}.pairs"], v[f"{p}.pair_days"] = f"{h['pairs']:,}", str(h["days"])
        v[f"{p}.paired"] = f"{h['paired_share']:.0f}%"
        for k in ("unhedged", "black", "mv"):
            v[f"{p}.sd.{k}"] = f"{1e4 * h['sd'][k]:.1f}"
        v[f"{p}.cost"] = f"{1e4 * h['mean_cost']['black']:.1f}"
        v[f"{p}.hedged_share"] = f"{100 * (1 - (h['sd']['black'] / h['sd']['unhedged']) ** 2):.0f}%"
    if bench:
        m = bench["machine"]
        v["cpu"], v["compiler"], v["flags"] = m["cpu"], m["compiler"], m["flags"]
        v["bench_table"] = table(
            ["Work", "NumPy/SciPy", "C++, 1 thread", f"C++, {bench['threads']} threads"],
            [
                [
                    name,
                    *(
                        f"{bench[key][c]['median'] / scale:.{d}f} {unit}" if c in bench[key] else "not run"
                        for c in (slow, "cpp_1", f"cpp_{bench['threads']}")
                    ),
                ]
                for name, key, slow, scale, d, unit in (
                    ("Price one option", "price_ns", "numpy_scipy", 1, 0, "ns"),
                    ("Implied volatility of one price", "implied_vol_ns", "numpy_scipy", 1, 0, "ns"),
                    ("SSVI and SVI fits of one snapshot", "ssvi_and_svi_fit_us", "scipy", 1e3, 2, "ms"),
                    ("The same plus the arbitrage-free fit", "arbitrage_free_fit_us", "none", 1e3, 2, "ms"),
                )
            ],
        )
        v["bench_cells"] = f"{bench['ssvi_and_svi_fit_us']['cells'] / bench['ssvi_and_svi_fit_us']['snapshots']:.0f}"
        v["bench_expiries"] = (
            f"{bench['ssvi_and_svi_fit_us']['expiries'] / bench['ssvi_and_svi_fit_us']['snapshots']:.1f}"
        )
        v["speed_fit"] = f"{bench['speedup']['ssvi_and_svi_1_thread']:.0f}"
        again = load("benchmark_repeat")["ssvi_and_svi_fit_us"]
        v["repeat_runs"] = str(again["scipy"]["repeats"])
        v["repeat_scipy"], v["repeat_cpp"] = (f"{again[k]['median'] / 1000:.1f} ms" for k in ("scipy", "cpp_1"))
        v["repeat_fit"] = f"{again['scipy']['median'] / again['cpp_1']['median']:.0f}"
        for name, key in (("fit_cpp", "cpp_1"), ("fit_scipy", "scipy")):
            v[name] = f"{bench['ssvi_and_svi_fit_us'][key]['median'] / 1000:.1f} ms"
        v["speed_iv"] = f"{bench['speedup']['implied_vol_1_thread']:.1f}"
    final = results.get("holdout")
    if final:
        q = final["q1"]
        v["q1_table"] = table(
            [
                "Method",
                "Error, vol points",
                "Error, 0.0001 BTC",
                "Outside the fitted strikes, vol points",
                "Arbitrage between traded strikes",
                "Arbitrage within 4 sd",
            ],
            [
                [
                    NAMES[m] + (" †" if m in CURVES else ""),
                    v[f"holdout.inside.{m}"],
                    v[f"holdout.btc.{m}"],
                    v[f"holdout.outside.{m}"],
                    v.get(f"holdout.arb.{m}", ""),
                    v.get(f"holdout.wide.{m}", ""),
                ]
                for m in (*SHOWN, "mark")
            ],
        )
        tau = {(1.0, 3.0): "1-3", (3.0, 10.0): "3-10", (10.0, 35.0): "10-35", (35.0, 400.1): "35-400"}
        z = {None: "z < -1.5", -1.5: "-1.5 to -0.5", -0.5: "-0.5 to 0.5", 0.5: "0.5 to 1.5", 1.5: "z > 1.5"}
        grid = {(tuple(b["tau"]), b["z"][0]): b for b in q["buckets"]}
        smooth = {
            (tuple(b["tau"]), b["z"][0]): min(b["vol"][m] for m in CURVES)
            for b in load("baselines")["holdout"]["buckets"]
        }
        shown = [key for key, b in grid.items() if "vol" in b]
        lost = [key for key in shown if grid[key]["vol"][final["entrant"]] > smooth[key]]
        v["cells"], v["cells_lost"] = str(len(shown)), str(len(lost))
        v["cells_lost_outer"] = str(sum(lo in (None, 1.5) for _, lo in lost))
        v["q1_buckets"] = table(
            ["Days to expiry", *z.values()],
            [
                [
                    name,
                    *(
                        " / ".join(f"{x:.2f}" for x in (b["vol"][final["entrant"]], smooth[t, lo], b["vol"]["linear"]))
                        if "vol" in b
                        else ""
                        for lo in z
                        for b in [grid[t, lo]]
                    ),
                ]
                for t, name in tau.items()
            ],
        )
        v["q2_table"] = table(
            [
                "Period",
                "Pairs",
                "Days",
                "Minimum variance (97.5% interval)",
                "Without its most influential day",
                "Same prices, constant volatility",
                "Smile delta (95% interval)",
            ],
            [
                [
                    p.capitalize(),
                    v[f"{p}.pairs"],
                    v[f"{p}.pair_days"],
                    v[f"{p}.P2"],
                    v[f"{p}.P2_without"],
                    v[f"{p}.same_path"],
                    v[f"{p}.smile"],
                ]
                for p in PERIODS
                if p in results
            ],
        )
        v["commit"] = final["provenance"]["commit"][:7]
    return v


PAGES = {"README.md": "docs/README.in.md", "FACTS.md": "docs/FACTS.in.md"}


def render(template: str, v: dict[str, str]) -> str:
    text = (ROOT / template).read_text(encoding="utf-8")
    missing = sorted({m for m in re.findall(r"\{\{([^}]+)\}\}", text) if m not in v})
    if missing:
        raise SystemExit(f"no result for: {', '.join(missing)}")
    return re.sub(r"\{\{([^}]+)\}\}", lambda m: v[m[1]], text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--show", action="store_true", help="print every available name and value")
    ap.add_argument("--figures-for", choices=PERIODS, default="holdout")
    a = ap.parse_args()
    results = {p: r for p in PERIODS if (r := load(p))}
    v = values(results)
    if a.show:
        print("\n".join(f"{k} = {x}" for k, x in v.items()))
        return
    if a.check:
        for page, template in PAGES.items():
            if (ROOT / page).read_text(encoding="utf-8") != render(template, v):
                sys.exit(f"{page} does not match results/: run python scripts/report.py")
        return
    figure_q1(results[a.figures_for], load("baselines")[a.figures_for], ROOT / "docs" / "q1_accuracy.png")
    figure_q2(results, load("controls"), ROOT / "docs" / "q2_hedging.png")
    for page, template in PAGES.items():
        (ROOT / page).write_text(render(template, v), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
