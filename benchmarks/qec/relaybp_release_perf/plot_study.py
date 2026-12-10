#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Charts and tables for the Relay-BP study, from the qec-<version>.jsonl files written by bench_relay.py.

--results takes one result set (a directory with qec-<version>.jsonl) or several. Several sets, for example
one per GPU type, are drawn in the same charts: every group of bars then holds one cluster per result set.
--prefix is put in front of the chart file names.

Writes into --out:
  decodes_per_s.png      throughput, one panel per (code, mode), bars per version grouped by p,
                         multipliers vs the oldest version on the newer bars
  us_per_iter.png        wall time per BP iteration (lower is better), same layout, "x faster" vs the oldest,
                         plus a "hard syndrome" group when the results hold that case
  headline_p<p>.png      decodes/s at one p (default 0.003) for both codes, one panel per mode
and, for a single result set only:
  report.md              tables: decodes/s, us/iter, iterations/s, mean iterations, convergence, LER, speedups,
                         and the hard-syndrome time per iteration
  summary.csv            one flat row per (version, code, case, p, mode)
Needs matplotlib (the "prep" venv of setup_envs.sh).
"""
import argparse
import csv
import glob
import json
import os
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the validated reference palette (light surface), text and grid tokens.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CODE_NAME = {
    "144_12_12": "Gross [[144,12,12]]",
    "288_12_18": "Two-gross [[288,12,18]]"
}
HARD = "hard"  # the point key of the hard-syndrome case (sampled points are keyed by p)
GAP = 0.7  # space between the clusters of two result sets, in bar widths


def vkey(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def gpu_name(rows):
    return next(iter(rows.values()))["env"]["gpu"].split(",")[0]


def points(sets, code, mode, hard=False):
    """The p values of one panel in order, followed by HARD when asked for and present."""
    have = {
        k[2] for _, rows in sets for k in rows if k[1] == code and k[3] == mode
    }
    return sorted(have - {HARD}) + ([HARD] if hard and HARD in have else [])


def hard_note(records):
    hr = [r for r in records if r.get("case") == HARD]
    if not hr:
        return ""
    its = sorted({round(r["mean_iters"]) for r in hr})
    n = f"{its[0]:,}" if len(its) == 1 else f"{its[0]:,} to {its[-1]:,}"
    ps = ", ".join(f"{p:g}" for p in sorted({r["p"] for r in hr}))
    runs = (f"No shot converges and each runs {n} iterations" if max(
        r["converged_frac"] for r in hr) == 0 else
            f"Each shot runs {n} iterations on average")
    return (
        f"Hard syndrome: [1, 0, 0, ...] in every shot, same decoder settings, priors of p = {ps}. "
        f"{runs}, so us/iter is the time per iteration with every shot busy to the end."
    )


def load(results):
    rows = {}
    for f in sorted(glob.glob(os.path.join(results, "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("failed"):
                    continue
                m = re.search(r"\d+\.\d+\.\d+", r["env"]["version"])
                r["env"]["version"] = m.group(0) if m else r["env"]["version"]
                point = HARD if r.get("case") == HARD else r["p"]
                rows[(r["env"]["version"], r["code"], point,
                      r["mode"])] = r  # a re-run replaces older rows
    return rows


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def yfmt(ax, top):
    """One tick style per axis: compact (2.5K) when the axis reaches 10,000; below that whole numbers,
    or one decimal when some ticks fall between them (2.5, 7.5)."""
    compact = top >= 10000
    whole = all(float(t).is_integer() for t in ax.get_yticks())
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(
            lambda y, _: (f"{y / 1000:g}K" if y else "0")
            if compact else (f"{y:,.0f}" if whole else f"{y:,.1f}")))


def bar_offsets(nsets, n):
    """Bar width and, per result set, the offsets of its n bars from the centre of a group."""
    span = nsets * n + (nsets - 1) * GAP
    width = (0.78 if nsets == 1 else 0.88) / span
    return width, [[(s * (n + GAP) + k + 0.5 - span / 2) * width
                    for k in range(n)]
                   for s in range(nsets)]


def group_ticks(ax, xs, names, sets, off):
    """Names of the bar groups. With several result sets every cluster is named and the group name sits
    below the cluster names."""
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    if len(sets) > 1:
        ax.tick_params(axis="x", which="major", pad=15, labelcolor=INK)
        ax.set_xticks([x + sum(o) / len(o) for x in xs for o in off],
                      minor=True)
        ax.set_xticklabels([label for _ in xs for label, _ in sets], minor=True)
        ax.tick_params(axis="x",
                       which="minor",
                       length=0,
                       pad=3,
                       labelsize=7.5,
                       labelcolor=INK2)


def gpus(sets):
    if len(sets) == 1:
        return f"1x {gpu_name(sets[0][1])}"
    return "One GPU each: " + ", ".join(
        g if label in g else f"{label} ({g})"
        for label, g in ((label, gpu_name(rows)) for label, rows in sets))


def footnote(sets):
    rows = sets[0][1]
    s = next(iter(rows.values()))["settings"]
    g = {
        c: rr["settings"]["gamma_dist"] for _, rws in sets
        for (_, c, _, _), rr in rws.items()
    }
    gam = ", ".join(
        f"{CODE_NAME[c].split()[0].lower()} {g[c]}" for c in CODE_NAME
        if c in g)
    return (
        f"{gpus(sets)}; cudaq-qec wheels from PyPI. Relay-BP: first leg {s['pre_iter']} iterations at gamma0 "
        f"{s['gamma0']}, up to {s['num_legs']} legs x {s['iters_per_leg']} iterations, stop at first solution "
        f"({s['stopping']}), gamma {gam}, {s['proc_float']}, repeatable={s['repeatable']}, clip "
        f"{s['clip_value']:g}.\nIBM bivariate-bicycle memory_Z circuits (trmue/relay), d noisy rounds + 1 "
        f"perfect, full DEM (joint XYZ). Decoded to observables. Time = wall clock around decode() / "
        f"decode_batch() from Python.")


def bars(ax,
         sets,
         versions,
         metric,
         key,
         xs,
         groups,
         width,
         off,
         lower_better=False):
    """One cluster of version bars per result set in every group; multipliers vs the oldest version of the
    same result set on the newer bars. key(version, group) is the row key. Returns the tallest bar."""
    top = 0.0
    for s, (_, rows) in enumerate(sets):
        for k, v in enumerate(versions):
            for x, grp in zip(xs, groups):
                r = rows.get(key(v, grp))
                if not r or r.get(metric) is None:
                    continue
                xc, y = x + off[s][k], r[metric]
                top = max(top, y)
                ax.bar(xc,
                       y,
                       width=width - 0.02 * min(1.0, width / 0.26),
                       color=SERIES[k],
                       zorder=2,
                       label=v if s == 0 and grp == groups[0] else None)
                base = rows.get(key(versions[0], grp))
                if k > 0 and base and base.get(metric):
                    ratio = base[metric] / y if lower_better else y / base[
                        metric]
                    ax.annotate(f"{ratio:.1f}x", (xc, y),
                                xytext=(0, 2),
                                textcoords="offset points",
                                ha="center",
                                va="bottom",
                                fontsize=7.5,
                                color=INK2)
    return top


def frame(fig, title, subtitle, note, legend_ax, versions):
    """Title, subtitle, legend and the note under the panels, at fixed distances from the figure edges."""
    h = fig.get_figheight()
    # A narrow figure has no room for the legend beside the title: it goes on the subtitle row.
    legend_top = 0.115 if fig.get_figwidth() >= 10.5 else 0.36
    hd, lab = legend_ax.get_legend_handles_labels()
    fig.legend(hd, [f"cudaq-qec {x}" for x in lab],
               loc="upper right",
               ncol=len(versions),
               frameon=False,
               fontsize=9,
               labelcolor=INK,
               bbox_to_anchor=(0.99, 1 - legend_top / h))
    fig.suptitle(title,
                 x=0.01,
                 y=1 - 0.115 / h,
                 ha="left",
                 fontsize=12,
                 color=INK,
                 fontweight="bold").set_in_layout(False)
    fig.text(0.01,
             1 - 0.42 / h,
             subtitle,
             fontsize=8.5,
             color=INK2,
             ha="left",
             va="top")
    fig.text(0.01,
             0.04 / h,
             note,
             fontsize=6.8,
             color=INK2,
             va="bottom",
             ha="left")
    lines = note.count("\n") + 1
    fig.tight_layout(rect=(0, (0.2 + 0.115 * lines) / h, 1, 1 - 0.68 / h))


def panels(sets,
           versions,
           metric,
           ylabel,
           title,
           path,
           lower_better=False,
           hard=False):
    keys = [k for _, rows in sets for k in rows]
    codes = [c for c in CODE_NAME if any(k[1] == c for k in keys)]
    modes = [m for m in ("serial", "batched") if any(k[3] == m for k in keys)]
    many = len(sets) > 1
    # One result set: codes down, modes across. Several: one full-width panel per (code, mode), so that the
    # clusters of all result sets fit side by side with their bar labels.
    cells = [(c, m) for c in codes for m in modes]
    ncols = 1 if many else len(modes)
    nrows = -(-len(cells) // ncols)
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=((11.0, 2.5 * nrows + 1.4) if many else
                                      (5.4 * ncols, 3.3 * nrows + 1.1)),
                             squeeze=False,
                             facecolor=SURFACE)
    width, off = bar_offsets(len(sets), len(versions))
    for idx, (code, mode) in enumerate(cells):
        ax = axes[idx // ncols][idx % ncols]
        style(ax)
        ps = points(sets, code, mode, hard)
        # The hard-syndrome group is not a p: it stands apart, behind a dotted rule.
        xs = [x + (0.3 if p == HARD else 0) for x, p in enumerate(ps)]
        top = bars(ax,
                   sets,
                   versions,
                   metric,
                   lambda v, p, c=code, m=mode: (v, c, p, m),
                   xs,
                   ps,
                   width,
                   off,
                   lower_better=lower_better)
        ax.set_ylim(0, top * 1.14 if top else 1)
        yfmt(ax, top * 1.14)
        group_ticks(
            ax, xs,
            ["hard syndrome" if p == HARD else f"p = {p:g}" for p in ps], sets,
            off)
        if HARD in ps and len(ps) > 1:
            ax.axvline(xs[-1] - 0.65,
                       color=INK2,
                       linewidth=0.7,
                       linestyle=(0, (1, 3)),
                       zorder=1)
        bs = next((r["batch_size"]
                   for _, rows in sets
                   for k, r in rows.items()
                   if k[1] == code and k[3] == mode), 1)
        sub = f"decode_batch(), {bs:,} shots per call" if mode == "batched" else "decode(), one shot per call"
        ax.set_title(f"{CODE_NAME[code]}  ·  {sub}",
                     fontsize=9.5,
                     color=INK,
                     loc="left")
        if idx % ncols == 0:
            # A full-width panel is low: the bracketed part of the label goes on a second line.
            ax.set_ylabel(ylabel.replace(" (",
                                         chr(10) + "(") if many else ylabel,
                          fontsize=8.5 if many else 9,
                          color=INK2)
    for ax in axes.flat[len(cells):]:
        ax.set_visible(False)
    where = "in the same group" if hard else "at the same p"
    extra = hard_note(
        r for _, rows in sets for r in rows.values()) if hard else ""
    note = "\n".join(
        textwrap.fill(par, int(165 * fig.get_figwidth() / 10.8))
        for par in (footnote(sets) +
                    ("\n" + extra if extra else "")).split("\n"))
    frame(
        fig, title,
        f"Bar labels: {'how many times faster than' if lower_better else 'speedup over'} "
        f"cudaq-qec {versions[0]} {'on the same GPU ' if many else ''}{where}",
        note, axes[0][0], versions)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def headline(sets, versions, p, path):
    """Decodes/s at one p: one panel per mode, both codes as groups."""
    keys = [k for _, rows in sets for k in rows if k[2] == p]
    modes = [m for m in ("serial", "batched") if any(k[3] == m for k in keys)]
    if not modes:
        return False
    many = len(sets) > 1
    fig, axes = plt.subplots(1,
                             len(modes),
                             figsize=((5.5 if many else 4.4) * len(modes), 4.3),
                             squeeze=False,
                             facecolor=SURFACE)
    width, off = bar_offsets(len(sets), len(versions))
    for j, mode in enumerate(modes):
        ax = axes[0][j]
        style(ax)
        codes = [
            c for c in CODE_NAME
            if any(k[1] == c and k[3] == mode for k in keys)
        ]
        xs = list(range(len(codes)))
        top = bars(ax,
                   sets,
                   versions,
                   "decodes_per_s",
                   lambda v, c, m=mode: (v, c, p, m),
                   xs,
                   codes,
                   width,
                   off)
        ax.set_ylim(0, top * 1.14 if top else 1)
        yfmt(ax, top * 1.14)
        names = []
        for c in codes:
            bs = next(r["batch_size"]
                      for _, rows in sets
                      for k, r in rows.items()
                      if k[1] == c and k[2] == p and k[3] == mode)
            names.append(CODE_NAME[c] +
                         (f"\nbatch {bs:,}" if mode == "batched" else ""))
        group_ticks(ax, xs, names, sets, off)
        ax.set_title("decode_batch()"
                     if mode == "batched" else "decode(), one shot per call",
                     fontsize=9.5,
                     color=INK,
                     loc="left")
        if j == 0:
            ax.set_ylabel("decodes / s, one GPU", fontsize=9, color=INK2)
    s = next(iter(sets[0][1].values()))["settings"]
    note = (
        f"{gpus(sets)}. Relay-BP-1 ({s['pre_iter']} + up to {s['num_legs']} x {s['iters_per_leg']} iterations, "
        f"first solution), {s['proc_float']}, decoded to observables.\n"
        f"IBM memory_Z circuits, joint XYZ DEM. Wall clock around decode() / decode_batch() from Python."
    )
    frame(
        fig, f"Relay-BP throughput by cudaq-qec release, p = {p:g}",
        f"Bar labels: speedup over cudaq-qec {versions[0]} "
        f"{'on the same GPU' if many else 'for the same code'}", note,
        axes[0][0], versions)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return True


def fmt(x, nd=1):
    return "" if x is None else f"{x:,.{nd}f}"


def flat_row(r, v, code, mode, x0, xp):
    return dict(version=v,
                code=code,
                case=r.get("case", "sampled"),
                p=r["p"],
                mode=mode,
                batch_size=r["batch_size"],
                bp_batch_size=r.get("bp_batch_size"),
                shots=r["shots"],
                elapsed_s=r["elapsed_s"],
                decodes_per_s=r["decodes_per_s"],
                iters_per_s=r["iters_per_s"],
                us_per_iter=r["us_per_iter"],
                mean_iters=r["mean_iters"],
                p99_iters=r["p99_iters"],
                max_iters=r["max_iters"],
                converged_frac=r["converged_frac"],
                logical_errors=r["logical_errors"],
                ler=r["ler"],
                speedup_vs_first=x0,
                speedup_vs_prev=xp,
                lat_ms_p50=r.get("lat_ms_p50"),
                lat_ms_p99=r.get("lat_ms_p99"),
                gpu=r["env"]["gpu"],
                wheel=r["env"]["wheel"],
                host=r["env"]["host"])


def hard_table(rows, versions, flat):
    """Time per iteration on the hard syndrome, one row per (code, variant, version)."""
    lines = [
        "## Hard syndrome [1, 0, 0, ...]: time per iteration", "",
        hard_note(rows.values()), "",
        "| Code | Rows | Cols | Variant | version | us/iter | iterations/s | iterations per shot | shots |"
        " x vs " + versions[0] + " | x vs previous |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|"
    ]
    for code in CODE_NAME:
        for mode in ("serial", "batched"):
            prev = None
            for v in versions:
                r = rows.get((v, code, HARD, mode))
                if not r:
                    continue
                base = rows.get((versions[0], code, HARD, mode))
                x0 = base["us_per_iter"] / r["us_per_iter"] if base else None
                xp = prev["us_per_iter"] / r["us_per_iter"] if prev else None
                variant = "Serial" if mode == "serial" else f"Batch ({r['batch_size']:,})"
                lines.append(
                    f"| {CODE_NAME[code]} | {r['input']['num_detectors']:,} | {r['input']['num_columns']:,} | "
                    f"{variant} | {v} | {fmt(r['us_per_iter'], 3)} | {fmt(r['iters_per_s'], 0)} | "
                    f"{fmt(r['mean_iters'], 0)} | {r['shots']:,} | {fmt(x0, 2)} | {fmt(xp, 2)} |"
                )
                flat.append(flat_row(r, v, code, mode, x0, xp))
                prev = r
    return lines + [""]


def report(rows, versions, out):
    one = [(None, rows)]
    lines = [
        "# Relay-BP study: cudaq-qec " + ", ".join(versions), "",
        footnote(one).replace("\n", " "), ""
    ]
    flat = []
    for code in CODE_NAME:
        for mode in ("serial", "batched"):
            keys = points(one, code, mode)
            if not keys:
                continue
            bs = next(rows[k]["batch_size"]
                      for k in rows
                      if k[1] == code and k[3] == mode)
            lines += [
                f"## {CODE_NAME[code]}, {mode}" +
                (f" (batch {bs:,})" if mode == "batched" else ""), "",
                "| p | version | decodes/s | us/iter | iterations/s | mean iters | p99 iters | converged |"
                " LER | x vs " + versions[0] + " | x vs previous |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            ]
            for p in keys:
                prev = None
                for v in versions:
                    r = rows.get((v, code, p, mode))
                    if not r:
                        continue
                    base = rows.get((versions[0], code, p, mode))
                    x0 = r["decodes_per_s"] / base[
                        "decodes_per_s"] if base else None
                    xp = r["decodes_per_s"] / prev[
                        "decodes_per_s"] if prev else None
                    lines.append(
                        f"| {p:g} | {v} | {fmt(r['decodes_per_s'])} | {fmt(r['us_per_iter'], 3)} | "
                        f"{fmt(r['iters_per_s'], 0)} | {fmt(r['mean_iters'])} | {fmt(r['p99_iters'], 0)} | "
                        f"{r['converged_frac']:.4f} | {r['ler']:.2e} | {fmt(x0, 2)} | {fmt(xp, 2)} |"
                    )
                    flat.append(flat_row(r, v, code, mode, x0, xp))
                    prev = r
            lines.append("")
    if any(k[2] == HARD for k in rows):
        lines += hard_table(rows, versions, flat)
    with open(os.path.join(out, "report.md"), "w", newline="\n") as f:
        f.write("\n".join(lines))
    if flat:
        with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(flat)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--results",
        required=True,
        nargs="+",
        help=
        "directory with qec-<version>.jsonl; several directories are drawn in the same charts"
    )
    ap.add_argument(
        "--labels",
        nargs="+",
        help=
        "chart name of each --results directory (default: the GPU name in its records)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--prefix",
        default="",
        help="prefix of the chart file names, e.g. relaybp_release_")
    ap.add_argument("--headline-p", type=float, default=0.003)
    a = ap.parse_args()
    if a.labels and len(a.labels) != len(a.results):
        raise SystemExit("--labels needs one name per --results directory")
    sets = []
    for i, d in enumerate(a.results):
        rows = load(d)
        if not rows:
            raise SystemExit(f"no results under {d}")
        sets.append(
            (a.labels[i] if a.labels else gpu_name(rows).replace("NVIDIA ", ""),
             rows))
    versions = sorted({k[0] for _, rows in sets for k in rows}, key=vkey)
    os.makedirs(a.out, exist_ok=True)
    sampled = [(label, {
        k: r for k, r in rows.items() if k[2] != HARD
    }) for label, rows in sets]
    if any(rows for _, rows in sampled):
        panels(sampled, versions, "decodes_per_s", "decodes / s",
               "Relay-BP throughput by cudaq-qec release",
               os.path.join(a.out, a.prefix + "decodes_per_s.png"))
    panels(sets,
           versions,
           "us_per_iter",
           "\u00b5s per BP iteration (lower is better)",
           "Relay-BP time per iteration by cudaq-qec release",
           os.path.join(a.out, a.prefix + "us_per_iter.png"),
           lower_better=True,
           hard=True)
    headline(sets, versions, a.headline_p,
             os.path.join(a.out, f"{a.prefix}headline_p{a.headline_p:g}.png"))
    if len(sets) == 1:
        report(sets[0][1], versions, a.out)
        print(f"# report in {a.out}")
    else:
        print(
            f"# charts of {len(sets)} result sets in {a.out} (report.md and summary.csv are written per set)"
        )


if __name__ == "__main__":
    main()
