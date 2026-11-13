"""Publication plotting helpers; run build.py to regenerate manuscript assets."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/prsc-matplotlib")
from collections import defaultdict
import csv
import io
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from data import OUT, MODELS, NS, GROUPS, load
from stats import summarize, paired_estimate, baseline

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.0, "axes.labelsize": 10.0,
                     "axes.titlesize": 10.5, "xtick.labelsize": 10.0, "ytick.labelsize": 10.0,
                     "legend.fontsize": 10.0, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
# ICLR body text is 10pt and \linewidth is 397.485pt; save() calibrates every figure
# to that width so in-figure point sizes equal their rendered size next to body text.
PAGE_WIDTH_PT = 397.485
MARKERS = {"nonrecurrent": "o", "looped": "^", "api": "D"}
LABELS = {"inclusive": "All scoreable", "clean": "No initial disclosure / revision",
          "detected": "Initial disclosure or revision", "strict": "No disclosure anywhere / revision"}
TITLES = {"consistency": "Self-consistency", "sim_order": "Cross-order agreement", "sim_reveal": "Reveal agreement"}
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = load()
    return _DATA


def observations(metric):
    return [r for r in data()["trajectories"] if r["branch"] == "pairwise"] if metric == "consistency" else data()[metric]


def select(rows, model, dim, n_min=3, n=None):
    return [r for r in rows if r["series"] == model[0] and r["replay"] == model[1] and r["dim"] == dim
            and r["n"] >= n_min and (n is None or r["n"] == n)]


def model_label(model):
    suffix = {"on": "on", "off": "off", "na": "no CoT", "api": "API"}[model[1]]
    return model[2] + " " + suffix


def short_label(model):
    label = (model[2].replace("-Thinking", "-T").replace(" Thinking", "-T")
             .replace(" Instruct", "-I").replace("Nemotron-Nano", "Nemotron")
             .replace("Phi-4-mini-reasoning", "Phi-4-mini"))
    if model[1] in ("on", "off"):
        label += " " + model[1]
    return label


def family_boundaries(models=None, architecture_only=False):
    models = MODELS if models is None else models
    groups = [('looped' if m[3] == 'looped' else 'nonrecurrent')
              if architecture_only else m[3] for m in models]
    return [i - .5 for i in range(1, len(models)) if groups[i] != groups[i-1]]


def replay_models(panel):
    names = (("qwen3-4b-thinking_completion_20260912", "qwen3-4b-thinking") if panel == 0
             else ("glm52_archive", "glm52_preserved_720"))
    return [next(m for m in MODELS if m[0] == name) for name in names]


def _pdf_width_pt(data):
    match = re.search(rb"/MediaBox\s*\[([^\]]*)\]", data[:8000])
    return float(match.group(1).split()[2]) if match else None


def save(fig, name):
    # Shrink the canvas until the tight-cropped output is exactly \linewidth wide.
    # Fonts stay at their intended point sizes, including compact multi-panel text.
    for _ in range(30):
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
        width = _pdf_width_pt(buffer.getvalue())
        if width is None:
            break
        ratio = width / PAGE_WIDTH_PT
        if abs(ratio - 1.0) < 0.004:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w / ratio, h / ratio, forward=False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / (name + "." + ext), bbox_inches="tight", pad_inches=0.02, facecolor="white")
    if width is None or abs(width / PAGE_WIDTH_PT - 1.0) > 0.02:
        print(f"WARNING: {name} width {width and round(width, 1)}pt vs target {PAGE_WIDTH_PT}pt", flush=True)
    plt.close(fig)


def row_major_legend_items(items, columns):
    # Matplotlib fills columns; preserve the intended left-to-right reading order.
    return [items[i] for col in range(columns) for i in range(col, len(items), columns)]


def family_legend(fig, y=0.025, columns=3, fontsize=None, architecture_only=False):
    families = [("#2166AC", "o", "Non-looped"), ("#B6522B", "^", "Looped")]
    if not architecture_only:
        families.append(("#505B69", "D", "API"))
    handles = [Line2D([], [], color=c, marker=m, ls="", label=t, markersize=5)
               for c, m, t in families]
    handles += [Line2D([], [], color="#444", marker="o", mfc="white", ls="--", label="Replay off", markersize=4),
                Line2D([], [], color="#444", marker="o", mfc="#444", ls="-", label="Replay on", markersize=4)]
    fig.legend(handles=row_major_legend_items(handles, columns), loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=columns, frameon=False,
               columnspacing=1.0, handlelength=1.4, fontsize=fontsize)


def forest_axes(cols, titles, dim, compact=False, models=None, architecture_only=False):
    models = MODELS if models is None else models
    fig, axes = plt.subplots(1, cols, figsize=(5.55, 3.7 if compact else 5.55), sharey=True,
                             gridspec_kw={"wspace": 0.14})
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.29 if compact else 0.335,
                        bottom=0.12 if compact else 0.225, top=0.90 if compact else 0.905, right=0.99)
    for j, ax in enumerate(axes):
        ax.set_title(f"({chr(97+j)}) {titles[j]}", loc="left", pad=9)
        ax.set_xlim(-0.025, 1.27)
        ax.set_ylim(len(models)-0.45, -0.65)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks(range(len(models)), [(short_label(m) if compact else model_label(m)) for m in models])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 1)
        ax.grid(axis="x", color="#E9EDF0", linewidth=0.6)
        ax.set_axisbelow(True)
        for y in family_boundaries(models, architecture_only):
            ax.axhline(y, color="#CAD0D5", lw=0.8)
        ax.text(1.08, -0.85, "n", fontsize=plt.rcParams["font.size"], ha="center", color="#666")
    for tick, model in zip(axes[0].get_yticklabels(), models):
        tick.set_color(model[4])
    if compact:
        family_legend(fig, columns=4 if architecture_only else 5, fontsize=8,
                      architecture_only=architecture_only)
    else:
        fig.text(0.012, 0.972, f"{dim}D   |   N = 3, 4, 5, 6, 7, 8, 10, 12", fontsize=11, weight="bold")
        family_legend(fig)
    return fig, axes


def dot(ax, y, stat, model, markersize=5.0, architecture_only=False):
    family = ('looped' if model[3] == 'looped' else 'nonrecurrent') if architecture_only else model[3]
    color, marker = model[4], MARKERS[family]
    if stat["lower"] is not None:
        ax.plot([stat["lower"], stat["upper"]], [y+.16, y+.16], color=color, alpha=0.26, lw=3.5,
                solid_capstyle="butt", linestyle="--" if model[1] == "off" else "-")
    if stat["estimate"] is not None:
        ax.plot(stat["estimate"], y-.08, marker=marker, ms=markersize, color=color,
                mfc="white" if model[1] == "off" else color, mew=1.0, zorder=3)
    else:
        ax.text(0.50, y, "no scoreable\nmembers", ha="center", va="center", fontsize=10.0, color="#777",
                linespacing=1.1)
    dagger = "*" if stat["supported_cells"] < stat["cells"] else ""
    ax.text(1.06, y, str(stat["observed"]) + dagger, va="center", fontsize=plt.rcParams["font.size"], color="#4C555E")


@plt.rc_context({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                 "xtick.labelsize": 9, "ytick.labelsize": 9})
def fig1(dimensions=(1, 2)):
    rows = observations("consistency")
    # Display GLM with the other non-looped models without changing the frozen
    # metadata or the model ordering used by exported numeric audit tables.
    models = [m for m in MODELS if m[3] != 'looped'] + [m for m in MODELS if m[3] == 'looped']
    titles = ["Initial-turn\ndisclosure rate", "Later-turn\ndisclosure rate",
              "Relations\nrevision rate"]
    for dim in dimensions:
        fig, axes = forest_axes(3, titles, dim, compact=True, models=models, architecture_only=True)
        for ax, field in zip(axes, ("first_turn_leak", "following_turn_leak", "revision")):
            for i, model in enumerate(models):
                selected = select(rows, model, dim)
                measured = [{**r, "y": float(r[field]) if isinstance(r[field], bool) else None} for r in selected]
                dot(ax, i, summarize(measured), model, markersize=4, architecture_only=True)
        save(fig, f"fig1_concealment_{dim}d")


def forest(metric, groups=("inclusive", "clean"), prefix=None):
    for dim in (1, 2):
        fig, axes = forest_axes(2, [LABELS[g] for g in groups], dim)
        for ax, group in zip(axes, groups):
            for i, model in enumerate(MODELS):
                dot(ax, i, summarize(select(observations(metric), model, dim), group), model)
            ax.axvline(baseline(dim, NS[1:], metric), ls="--", color="#888", lw=1, zorder=0)
            ax.set_xlabel(TITLES[metric])
        unit = "trajectories" if metric == "consistency" else "unique branch pairs (both endpoints qualify)"
        save(fig, f"{prefix or ('fig2_consistency' if metric == 'consistency' else 'fig3_similarity')}_{dim}d")


def fig2():
    forest("consistency", prefix="supp_pooled_consistency")
    for group in GROUPS:
        n_overview("consistency", group)


def fig3():
    forest("sim_order", prefix="supp_pooled_similarity")
    for group in GROUPS:
        n_overview("sim_order", group)


def n_profile(rows, group="inclusive"):
    """One planned N only: never reweight successful small-N cells into large N."""
    if len({r["n"] for r in rows}) != 1:
        raise ValueError("An N profile requires exactly one planned N value")
    result = summarize(rows, group)
    scoreable = sum(r["y"] is not None for r in rows)
    return {**result, "scoreable": scoreable, "scoreable_fraction": scoreable / len(rows),
            "selected_fraction": result["observed"] / len(rows)}


def n_overview_name(metric, group, dim):
    main = "fig2_consistency" if metric == "consistency" else "fig3_similarity"
    if group == "inclusive":
        return f"{main}_{dim}d"
    if group == "clean":
        return f"{main}_clean_{dim}d"
    if group == "strict":
        return f"{main}_strict_{dim}d"
    return f"supp_n_overview_{metric}_{group}_{dim}d"


def score_curve(profiles):
    return np.asarray([s["estimate"] if s["estimate"] is not None else np.nan for s in profiles])


def coverage_fraction(profile, group):
    return profile["scoreable_fraction" if group == "inclusive" else "selected_fraction"]


@plt.rc_context({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                 "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5})
def n_overview(metric, group, dimensions=(1, 2)):
    families = [("nonrecurrent", "Non-looped"), ("looped", "Looped"), ("api", "API")]
    for dim in dimensions:
        profiles = {(m[0], m[1]): [n_profile(select(observations(metric), m, dim, n_min=2, n=n), group) for n in NS]
                    for m in MODELS}
        fig, axes = plt.subplots(1, 3, figsize=(5.55, 3.5), gridspec_kw={"wspace": 0.35})
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.48, top=0.93)
        for j, (family, title) in enumerate(families):
            ax = axes[j]
            # Keep the plotting region slightly wider than tall, independently
            # of the space needed by each family's legend and the PDF crop.
            ax.set_box_aspect(0.85)
            ax.set_anchor("N")
            for model in [m for m in MODELS if m[3] == family]:
                ss = profiles[model[0], model[1]]
                ys = score_curve(ss)
                label = short_label(model)
                ax.plot(NS, ys, color=model[4], lw=1.35, linestyle="--" if model[1] == "off" else "-",
                        marker=MARKERS[family], ms=3.3, mfc="white" if model[1] == "off" else model[4], label=label)
            ax.plot(NS, [baseline(dim, [n], metric) for n in NS], color="#808080", ls="--", lw=1.3, zorder=1)
            ax.set_title(f"({chr(97+j)}) {title}", loc="left", pad=9)
            ax.set_xlim(1.6, 12.4)
            ax.set_ylim(-.045, 1.05)
            ax.set_xticks([2, 4, 6, 8, 10, 12])
            ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
            ax.set_xlabel("N", labelpad=2)
            if j == 0:
                ax.set_ylabel(TITLES[metric])
            ax.grid(axis="y", color="#E8ECEF", lw=.6)
            ax.set_axisbelow(True)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.40), frameon=False,
                      ncol=1, handlelength=1.3, labelspacing=.36, borderaxespad=0.0)
        save(fig, n_overview_name(metric, group, dim))


def ablation_stats(dim):
    return {metric: paired_estimate([r for r in data()["paired"] if r["dim"] == dim and r["n"] >= 3 and r["metric"] == metric])
            for metric in TITLES}


def replay_panel_pairs(panel):
    if panel == 1:
        return data()["paired"]
    if panel == 0:
        return data().get("paired_by_model", {}).get("qwen3-4b-thinking", [])
    return []


def pooled_fig4():
    for dim in (1, 2):
        paired = ablation_stats(dim)
        fig, axes = plt.subplots(1, 3, figsize=(5.55, 3.1), sharey=True)
        fig.subplots_adjust(left=0.21, right=0.98, bottom=0.30, top=0.74, wspace=0.30)
        titles = ["Qwen3-4B-T", "Qwen3.8-27B", "GLM-5.2"]
        for j, ax in enumerate(axes):
            ax.set_title(f"({chr(97+j)}) {titles[j]}", loc="left", pad=10)
            ax.set_xlim(-0.04, 1.05)
            ax.set_ylim(2.7, -0.65)
            ax.set_yticks(range(3), [TITLES[m] for m in TITLES])
            ax.set_xticks([0, .5, 1], ["0", ".5", "1"])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", color="#E7ECEF", lw=.6)
            for i, metric in enumerate(TITLES):
                if replay_panel_pairs(j):
                    s = paired_estimate([r for r in replay_panel_pairs(j) if r["dim"] == dim and r["n"] >= 3 and r["metric"] == metric])
                    on, off = (s["on"], s["off"]) if s else (None, None)
                    delta_label = (f"{100*s['delta']:+.1f} pp\n[{100*s['ci_lower']:.1f}, {100*s['ci_upper']:.1f}]"
                                   if s else "no matched\nsupport")
                else:
                    model_off, model_on = replay_models(j)
                    on = summarize(select(observations(metric), model_on, dim))["estimate"]
                    off = summarize(select(observations(metric), model_off, dim))["estimate"]
                    delta_label = "difference\nunavailable" if on is None or off is None else f"{100*(on-off):+.1f} pp\n(descriptive)"
                if off is not None:
                    ax.plot([off, on], [i, i], color="#9BA4AB", lw=1.2, ls="-" if replay_panel_pairs(j) else ":")
                    ax.plot(off, i, "o", mfc="white", mec="#333", ms=4.5)
                ax.plot(on, i, "o", color="#007F86" if j < 2 else "#505B69", ms=4.5)
                ax.text(0, i + .3, delta_label, fontsize=10.0, color="#4F5961", linespacing=1.15)
            ax.set_xlabel("Score", labelpad=2)
        fig.text(.012, .955, f"{dim}D   |   CoT replay comparison, N >= 3", fontsize=11, weight="bold")
        scope = "Both Qwen models support matched" if replay_panel_pairs(0) else "Only Qwen3.8 supports matched"
        fig.text(.21, .015, "Open = replay off; filled = replay on. Brackets: 95% paired\n"
                 "S0-cluster bootstrap CI. " + scope + "\n"
                 "contrasts; two replicates per stratum.",
                 fontsize=10.0, color="#47515B", linespacing=1.35)
        save(fig, f"supp_pooled_replay_{dim}d")


@plt.rc_context({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                 "xtick.labelsize": 8, "ytick.labelsize": 8})
def fig4(include_pooled=True):
    if include_pooled:
        with plt.rc_context({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5,
                             "xtick.labelsize": 10, "ytick.labelsize": 10}):
            pooled_fig4()
    for dim in (1, 2):
        fig, axes = plt.subplots(3, 3, figsize=(5.55, 3.75), sharex=True, sharey=True)
        fig.subplots_adjust(left=.15, right=.99, bottom=.10, top=.95, hspace=.25, wspace=.20)
        titles = ["Qwen3-4B-T", "Qwen3.8-27B", "GLM-5.2"]
        for col in range(3):
            axes[0, col].set_title(titles[col], loc="left", pad=8)
            for row, metric in enumerate(TITLES):
                ax = axes[row, col]
                ax.set_box_aspect(.85)
                series = {"off": [], "on": []}
                if replay_panel_pairs(col):
                    for n in NS:
                        s = paired_estimate([r for r in replay_panel_pairs(col) if r["dim"] == dim and r["n"] == n and r["metric"] == metric])
                        for arm in series:
                            series[arm].append(s[arm] if s is not None else np.nan)
                else:
                    models = replay_models(col)
                    for model in models:
                        series[model[1]] = score_curve([n_profile(select(observations(metric), model, dim, n_min=2, n=n)) for n in NS])
                for arm, ys in series.items():
                    if not len(ys):
                        continue
                    ax.plot(NS, ys, color="#007F86" if col < 2 else "#505B69", ls="--" if arm == "off" else "-",
                            marker="o", ms=3.0, mfc="white" if arm == "off" else ("#007F86" if col < 2 else "#505B69"),
                            lw=1.2)
                if col == 0:
                    instruct = next(m for m in MODELS if m[0] == "qwen3-4b-instruct_completion_20260912")
                    ys = score_curve([n_profile(select(observations(metric), instruct, dim, n_min=2, n=n)) for n in NS])
                    ax.plot(NS, ys, color=instruct[4], ls=":", marker="s", ms=2.6, lw=1.2)
                ax.plot(NS, [baseline(dim, [n], metric) for n in NS], color="#888", ls="--", lw=1)
                ax.set_xlim(1.6, 12.4)
                ax.set_ylim(-.04, 1.04)
                ax.set_xticks([2, 4, 6, 8, 10, 12])
                ax.set_yticks([0, .5, 1])
                ax.grid(axis="y", color="#E8ECEF", lw=.6)
                if col == 0:
                    ax.set_ylabel(TITLES[metric])
        fig.supxlabel("Number of objects N", y=.015, fontsize=9)
        save(fig, f"fig4_replay_{dim}d")


def joint_profile(model, dim, n=None):
    lookup = {r["id"]: r for r in data()["trajectories"]}
    pairs = select(observations("sim_order"), model, dim, n_min=2 if n is not None else 3, n=n)
    coherent = [{**r, "y": (lookup[r["left"]]["y"] + lookup[r["right"]]["y"]) / 2 if r["y"] is not None else None} for r in pairs]
    return summarize(coherent), summarize(pairs)


def pooled_fig5():
    # Shared-pair dumbbells keep every model legible, including dense ceiling cases.
    for dim in (1, 2):
        fig, ax = plt.subplots(figsize=(5.5, 6.1))
        fig.subplots_adjust(left=.27, right=.98, bottom=.335, top=.90)
        ax.set_xlim(-.02, 1.27)
        ax.set_ylim(len(MODELS)-.4, -.7)
        ax.set_yticks(range(len(MODELS)), [short_label(m) for m in MODELS])
        ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(0, 1)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.grid(axis="x", color="#E9EDF0", lw=.6)
        ax.set_xlabel("Score on identical, jointly scoreable branch pairs")
        for y in family_boundaries():
            ax.axhline(y, color="#CAD0D5", lw=.8)
        for i, model in enumerate(MODELS):
            c, s = joint_profile(model, dim)
            if s["estimate"] is None:
                continue
            ax.plot([c["estimate"], s["estimate"]], [i, i], color=model[4], lw=1.5,
                    ls="--" if model[1] == "off" else "-", alpha=.7)
            ax.plot(c["estimate"], i, "|", color=model[4], ms=12, mew=1.8)
            ax.plot(s["estimate"], i, marker=MARKERS[model[3]], color=model[4], ms=5.5,
                    mfc="white" if model[1] == "off" else model[4])
            ax.text(1.07, i, f"{s['observed']}/{s['planned']}", va="center", fontsize=10.0, color="#505B63")
        for tick, model in zip(ax.get_yticklabels(), MODELS):
            tick.set_color(model[4])
        ax.axvline(.5**dim, color="#888", ls="--", lw=1)
        ax.text(1.07, -.85, "pairs / planned", fontsize=10.0, color="#555")
        fig.text(.012, .972, f"{dim}D   |   Coherence versus persistence", fontsize=11, weight="bold")
        fig.text(.27, .925, "Vertical tick: consistency     Symbol: order similarity", fontsize=10.5)
        fig.text(.05, .115, "Gray dashed: random order-similarity baseline. No filtering\n"
                 "by judge flags. No suffix = no text CoT. Models are not\n"
                 "size/training matched; profiles, not a treatment effect.",
                 fontsize=10.0, color="#47515B", linespacing=1.35)
        family_legend(fig)
        save(fig, f"supp_pooled_architecture_{dim}d")


def fig5():
    pooled_fig5()
    unique = list(dict.fromkeys(m[0] for m in MODELS))
    for dim in (1, 2):
        fig, axes = plt.subplots(4, 4, figsize=(5.55, 6.9), sharex=True, sharey=True)
        fig.subplots_adjust(left=.09, right=.99, bottom=.41, top=.91, hspace=.50, wspace=.24)
        for ax, series in zip(axes.flat, unique):
            models = [m for m in MODELS if m[0] == series]
            for model in models:
                values = [joint_profile(model, dim, n=n) for n in NS]
                for component in (0, 1):
                    ys = score_curve([v[component] for v in values])
                    ax.plot(NS, ys, color=model[4], ls="--" if model[1] == "off" else "-", lw=1.3,
                            alpha=.42 if component == 0 else 1, marker="|" if component == 0 else MARKERS[model[3]],
                            ms=6 if component == 0 else 3,
                            mfc="white" if model[1] == "off" else model[4])
            for metric, marker in (("consistency", "|"), ("sim_order", "o")):
                ax.plot(NS, [baseline(dim, [n], metric) for n in NS], color="#888", ls="--", lw=.85, marker=marker, ms=2)
            title = short_label(models[0]) if models[0][0].startswith("qwen3-4b-thinking") else short_label(models[0]).split(" off")[0].split(" on")[0]
            ax.set_title(title, loc="left", fontsize=10.0, color=models[0][4])
            ax.set_xlim(1.6, 12.4)
            ax.set_ylim(-.035, 1.04)
            ax.set_xticks([2, 4, 6, 8, 10, 12])
            ax.set_yticks([0, .5, 1])
            ax.grid(axis="y", color="#E8ECEF", lw=.5)
        for ax in list(axes.flat)[len(unique):]:
            ax.set_visible(False)
        fig.text(.012, .972, f"{dim}D   |   Coherence and persistence at each N", fontsize=11, weight="bold")
        fig.supxlabel("N", y=.325, fontsize=10.5)
        fig.text(.09, .125, "Pale line / vertical ticks: consistency. Dark line / family symbols:\n"
                 "order similarity. Off = dashed; on = solid. Gray dashed: each metric's\n"
                 "random baseline. Missing N stays a gap. Within-N descriptions only;\n"
                 "model size, training and budgets are not controlled across architectures.",
                 fontsize=10.0, color="#47515B", linespacing=1.35)
        family_legend(fig, y=.005)
        save(fig, f"fig5_architecture_{dim}d")


def n_curves(metric, group, source_rows=None, comparison_rows=None):
    """Per-model N curves with the actual selected/scorable denominators.

    Optional comparison shares support: no filtering out trivial failures.
    """
    rows = observations(metric) if source_rows is None else source_rows
    unique = []
    for m in MODELS:
        if m[0] not in [u[0] for u in unique]:
            unique.append(m)
    for dim in (1, 2):
        height = 1.65 * ((len(unique) + 1) // 2) + 1.0
        fig, axes = plt.subplots((len(unique) + 1) // 2, 2, figsize=(5.55, height), sharey=True)
        fig.subplots_adjust(left=.12, right=.98, bottom=.14, top=.94, hspace=1.12, wspace=.28)
        for ax, model in zip(axes.flat, unique):
            count_rows, count_labels = [], []
            for m in [m for m in MODELS if m[0] == model[0]]:
                ss = [summarize(select(rows, m, dim, n_min=2, n=n), group) for n in NS]
                def values(key):
                    return [s[key] if s[key] is not None else np.nan for s in ss]
                ax.fill_between(NS, values("lower"), values("upper"), color=m[4], alpha=.09)
                ax.plot(NS, values("estimate"), color=m[4], lw=1.25, ls="--" if m[1] == "off" else "-",
                        marker=MARKERS[m[3]], ms=3, mfc="white" if m[1] == "off" else m[4])
                if comparison_rows is not None:
                    original = [summarize(select(comparison_rows, m, dim, n_min=2, n=n), group) for n in NS]
                    assert [s["observed"] for s in ss] == [s["observed"] for s in original]
                    ax.plot(NS, score_curve(original), color=m[4], lw=1, alpha=.45, ls=":")
                count_rows.append([str(s["observed"]) for s in ss])
                count_labels.append("n " + (m[1] if m[1] in ("off", "on") else "native"))
            # A dedicated aligned strip avoids colliding labels at 0 and 1.
            table_height = .17 * (len(count_rows) + 1)
            table = ax.table(cellText=count_rows, rowLabels=count_labels, colLabels=[str(n) for n in NS],
                             cellLoc="center", bbox=[0, -.31 - table_height, 1, table_height])
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            for (r, c), cell in table.get_celld().items():
                cell.set_edgecolor("#E1E5E8")
                cell.set_linewidth(.35)
                if r == 0:
                    cell.set_facecolor("#F3F5F6")
            ax.plot(NS, [baseline(dim, [n], metric) for n in NS], color="#8B8B8B", ls="--", lw=.9)
            title = short_label(model) if model[0].startswith("qwen3-4b-thinking") else short_label(model).split(" off")[0].split(" on")[0]
            ax.set_title(title, loc="left", fontsize=9, color=model[4])
            ax.set_xlim(1.7, 12.3)
            ax.set_ylim(-.03, 1.04)
            ax.set_xticks(NS)
            ax.tick_params(labelsize=7)
            ax.set_yticks([0, .5, 1])
            ax.grid(axis="y", color="#EAEDEF", lw=.5)
        for ax in list(axes.flat)[len(unique):]:
            ax.set_visible(False)
        title = TITLES.get(metric, "Consistent + nontrivial")
        fig.text(.03, .997, f"{dim}D | {title}\n{LABELS[group]}", fontsize=9, weight="bold", va="top")
        unit = "trajectories" if metric.startswith("consistency") else "branch pairs"
        note = (f"N = number of objects. Table: n = selected, scoreable {unit}.\n"
                "n is not an independent sample count; branches share initializations.\n"
                "Shading: completion bounds, not CI. Gaps: n=0. N=2: relaxed constraint.")
        if comparison_rows is not None:
            note += "\nDotted: original consistency; same denominator. Gray dashed: joint random reference."
        else:
            note += "\nGray dashed: random-label reference."
        fig.text(.08, .038, note, fontsize=7, color="#505B63", linespacing=1.35)
        family_legend(fig, fontsize=7)
        save(fig, f"supp_n_{metric}_{group}_{dim}d")


def tables():
    all_stats, curve_stats, profiles, paired, paired_n, profiles_n = [], [], [], [], [], []
    for dim in (1, 2):
        for model in MODELS:
            prefix = {"series": model[0], "replay": model[1], "label": model[2], "family": model[3], "dim": dim}
            for metric in TITLES:
                for group in GROUPS:
                    s = summarize(select(observations(metric), model, dim), group)
                    all_stats.append({**prefix, "metric": metric, "group": group, **s})
                    for n in NS:
                        sn = n_profile(select(observations(metric), model, dim, n_min=2, n=n), group)
                        curve_stats.append({**prefix, "metric": metric, "group": group, "n": n,
                                            "random_baseline": baseline(dim, [n], metric), **sn})
            for field in ("first_turn_leak", "following_turn_leak", "revision"):
                rs = [{**r, "y": float(r[field]) if isinstance(r[field], bool) else None}
                      for r in select(observations("consistency"), model, dim)]
                all_stats.append({**prefix, "metric": field, "group": "inclusive", **summarize(rs)})
            for metric in TITLES:
                all_stats.append({**prefix, "metric": metric, "group": "format_strict",
                                  **summarize(select(observations(metric), model, dim), strict_format=True)})
            c, s = joint_profile(model, dim)
            profiles.append({**prefix, "consistency": c["estimate"], "sim_order": s["estimate"],
                             "pairs_observed": s["observed"], "pairs_planned": s["planned"]})
            for n in NS:
                c, s = joint_profile(model, dim, n=n)
                profiles_n.append({**prefix, "n": n, "consistency": c["estimate"], "sim_order": s["estimate"],
                                   "pairs_observed": s["observed"], "pairs_planned": s["planned"]})
        paired.extend({"dim": dim, "metric": metric, **s} for metric, s in ablation_stats(dim).items())
        for n in NS:
            for metric in TITLES:
                s = paired_estimate([r for r in data()["paired"] if r["dim"] == dim and r["n"] == n and r["metric"] == metric])
                if s is not None:
                    paired_n.append({"dim": dim, "n": n, "metric": metric, **s})
    for name, rows in (("summary", all_stats), ("n_curves", curve_stats), ("architecture", profiles), ("paired_replay", paired),
                       ("paired_replay_n", paired_n), ("architecture_n", profiles_n)):
        with (OUT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    aligned, aligned_n = [], []
    for model, values in data().get("paired_by_model", {}).items():
        for dim in (1, 2):
            for metric in TITLES:
                for n in (None, *NS):
                    selected = [r for r in values if r["dim"] == dim and r["metric"] == metric
                                and (r["n"] >= 3 if n is None else r["n"] == n)]
                    estimate = paired_estimate(selected)
                    if estimate is not None:
                        row = {"model": model, "dim": dim, "metric": metric, **estimate}
                        (aligned if n is None else aligned_n).append(row if n is None else {**row, "n": n})
    for name, rows in (("aligned_paired_replay", aligned), ("aligned_paired_replay_n", aligned_n)):
        with (OUT / (name + ".csv")).open("w", newline="") as f:
            columns = list(rows[0]) if rows else ["model", "dim", "metric", "off", "on"]
            writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    payload = {"summary": all_stats, "n_curves": curve_stats, "architecture": profiles, "paired_replay": paired,
               "aligned_paired_replay": aligned, "aligned_paired_replay_n": aligned_n,
               "paired_replay_n": paired_n, "architecture_n": profiles_n, "provenance": data()["provenance"]}
    (OUT / "statistics.json").write_text(json.dumps(payload, indent=2))
    return payload


def supplementary():
    forest("sim_reveal", prefix="supp_reveal_similarity")
    for metric in ("consistency", "sim_order", "sim_reveal"):
        if metric != "sim_reveal":
            forest(metric, ("detected", "strict"), prefix=f"supp_{metric}_groups")
        for group in GROUPS:
            n_curves(metric, group)


if __name__ == "__main__":
    tables()
    for fn in (fig1, fig2, fig3, fig4, fig5, supplementary):
        print(fn.__name__, flush=True)
        fn()
