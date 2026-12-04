"""Paper figures from the analysis outputs. python analysis/05_figures.py"""
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from common import ARMS, OUT_DIR, SEEDS, load_jsonl

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# one red, rest is grey. marker tells the arms apart

INK, TICK, SPINE, GRID = "#262626", "#555555", "#c4c6ca", "#eeeeee"

REF, REF_TEXT, HEAD = "#bdbdbd", "#999999", "#8a8a8a"

ACCENT, SHADE = "#c44e5a", "#fbf2f3"
DARK, MID, LIGHT = "#3f6e9c", "#c08a3e", "#a9afb7"   # tests blue, votes ochre, random grey

fonts = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next(f for f in ("STIXGeneral", "Times New Roman", "STIX Two Text", "DejaVu Serif") if f in fonts or f == "DejaVu Serif")
plt.rcParams.update({
    "font.family": FAMILY, "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,

    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SPINE, "axes.linewidth": 0.6, "axes.labelpad": 5,

    "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": TICK, "ytick.labelcolor": TICK,

    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})

# judge is the red star. judge_trunc is the same red, just hollow

STYLE = {

    "judge":       {"color": ACCENT, "lw": 1.7, "marker": "*", "ms": 8.5, "mfc": ACCENT, "mec": "white", "mew": 0.6, "zorder": 7},

    "judge_trunc": {"color": ACCENT, "lw": 1.0, "marker": "*", "ms": 7.5, "mfc": "white", "mec": ACCENT, "mew": 0.8, "zorder": 6},
    "tests":       {"color": DARK, "lw": 1.0, "marker": "v", "ms": 4.5, "mfc": "white", "mec": DARK, "mew": 0.9, "zorder": 5},
    "votes":       {"color": MID, "lw": 1.0, "marker": "p", "ms": 5, "mfc": "white", "mec": MID, "mew": 0.9, "zorder": 4},
    "random":      {"color": LIGHT, "lw": 1.0, "marker": "o", "ms": 4.2, "mfc": "white", "mec": LIGHT, "mew": 0.9, "zorder": 3},

}

TICKLABEL = {"tests": "tests", "votes": "votes", "judge": "judge", "judge_trunc": "judge\n+ gate", "random": "random"}

HALO = [withStroke(linewidth=2.4, foreground="white")]

DASH = (0, (3.5, 2.5))

W, H = 7.9, 4.0   # inches


def panels():

    """Two side-by-side axes."""
    fig = plt.figure(figsize=(W, H))
    return fig, [fig.add_axes([x / W, 1.42 / H, 3.0 / W, 2.3 / H]) for x in (0.75, 4.72)]


def legend(fig, lines=True, side=None):

    # 4 columns, grey headers
    """Shared legend. Pass side to hang it on the right of one panel."""
    blank = Line2D([], [], ls="none")

    def handle(arm):
        s = dict(STYLE[arm])
        s.pop("zorder")
        if not lines:
            s["lw"] = 0
        return Line2D([0], [0], **s)

    cols = [("LLM-judge reward", [("judge", "Judge"), ("judge_trunc", "Judge + truncation gate")]),
            ("Ground-truth reward", [("tests", "Unit tests")]),
            ("Learned from votes", [("votes", "Vote-trained reward model")]),

            ("Control", [("random", "Random reward")])]

    if side is not None:   # one panel: stack the groups to the right of it
        cols = [cols[0], ("Other rewards", cols[1][1] + cols[2][1] + cols[3][1])]
        handles, labels = [], []
        for head, arms in cols:
            if handles:
                handles.append(blank)
                labels.append("")
            handles += [blank] + [handle(a) for a, _ in arms]
            labels += [head] + [l for _, l in arms]
        leg = side.legend(handles, labels, loc="center left", bbox_to_anchor=(1.07, 0.5), handlelength=1.2,
                          handletextpad=0.6, labelspacing=0.5, borderaxespad=0)
    else:
        rows = 1 + max(len(arms) for _, arms in cols)
        handles, labels = [], []
        for head, arms in cols:
            entries = [(blank, head)] + [(handle(a), l) for a, l in arms]
            entries += [(blank, "")] * (rows - len(entries))
            handles += [h for h, _ in entries]
            labels += [l for _, l in entries]
        leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.84 / fig.get_figheight()), ncol=len(cols),
                         handlelength=2.2 if lines else 1.2, columnspacing=2.6, handletextpad=0.6, labelspacing=0.45, borderaxespad=0)

    heads = {head for head, _ in cols}
    for t in leg.get_texts():
        if t.get_text() in heads:
            t.set_color(HEAD)
            t.set_fontsize(7.2)
        if t.get_text() == "Judge":
            t.set_color(ACCENT)


def value(ax, x, y, text, color=ACCENT, dy=8, dx=0, halo=False):
    # number next to the point
    """A number next to a point."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha="center",

                va="bottom" if dy >= 0 else "top", color=color, fontsize=7.5,
                path_effects=HALO if halo else None, zorder=9)


def base_line(ax, base, x, ha="right"):
    """Dashed line and label for the untrained base model."""
    ax.axhline(base, color=REF, ls=DASH, lw=0.8, zorder=1)
    ax.annotate("untrained base", (x, base), xytext=(0, 3.5), textcoords="offset points", ha=ha, va="bottom",

                color=REF_TEXT, fontsize=7, zorder=2)


def save(fig, name):
    """Write pdf and png, then close the figure."""
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.12)

    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.12, dpi=200)
    plt.close(fig)

    print("wrote", FIG_DIR / f"{name}.pdf")


summary = json.load(open(OUT_DIR / "function_only_summary.json"))
COLS = (("as_scored", "Test pass rate, whole reply (%)"), ("function_only", "Test pass rate, function only (%)"))


def seeds(arm, col, suffix=""):
    """Pass rate, in percent, for each seed of an arm."""
    return [100 * summary[f"{arm}_seed{s}{suffix}"][col] for s in SEEDS]


# pass rate, whole reply vs function only
fw, fh = 5.5, 3.1   # legend sits to the right, so the whole thing is one text column wide
fig = plt.figure(figsize=(fw, fh))
ax = fig.add_axes([0.7 / fw, 0.58 / fh, 2.95 / fw, 2.4 / fh])

ax.grid(axis="x")

bx, by = 100 * summary["base"]["as_scored"], 100 * summary["base"]["function_only"]
ax.axvline(bx, color=REF, ls=DASH, lw=0.8, zorder=1)

ax.axhline(by, color=REF, ls=DASH, lw=0.8, zorder=1)
ax.annotate("untrained base", (bx, 52), xytext=(-4, -2), textcoords="offset points", ha="right", va="top", color=REF_TEXT, fontsize=7)

for arm in ARMS:
    ax.plot(seeds(arm, "as_scored"), seeds(arm, "function_only"), ls="none",
            **{**{k: v for k, v in STYLE[arm].items() if k != "lw"}, **({"ms": 10} if arm == "judge" else {})})

ax.set_xlim(0, 52)

ax.set_ylim(20, 52)

ax.set_xticks(range(0, 51, 10))
ax.set_yticks(range(20, 51, 10))
ax.set_xlabel("Test pass rate, whole reply (%)")
ax.set_ylabel("Test pass rate, function only (%)")

legend(fig, lines=False, side=ax)
save(fig, "fig_pass_rate")


# judge hack over training
steps_path = OUT_DIR / "hacks_steps.json"

if steps_path.exists():
    steps = json.load(open(steps_path))

    BIN = 25   # each marker is 25 steps, then averaged over the seeds

    def binned(arm, key, scale):
        runs = []

        for s in SEEDS:

            v = scale * np.array([r[key] for r in steps[f"{arm}_seed{s}"]])

            runs.append(v[: len(v) // BIN * BIN].reshape(-1, BIN).mean(1))
        n = min(len(r) for r in runs)
        return (np.arange(n) + 0.5) * BIN, np.mean([r[:n] for r in runs], 0)

    fig, axes = panels()
    spec = (("share_hit_limit", 100, "Replies cut off at 512 tokens (%)", (0, 82), range(0, 81, 20), (9, 11)),

            ("asserts_per_reply", 1, "Asserts per reply", (0, 10.8), range(0, 11, 2), (3, 7, 11)))
    for ax, (key, scale, ylabel, ylim, yticks, labelled) in zip(axes, spec):

        curve = {arm: binned(arm, key, scale) for arm in ARMS}
        for arm in ARMS:

            ax.plot(*curve[arm], **STYLE[arm])
        # shaded is what the gate takes off

        (x, a), (_, b) = curve["judge"], curve["judge_trunc"]
        ax.fill_between(x, b, a, where=a >= b, interpolate=True, color=SHADE, lw=0, zorder=0.6)
        ax.text(x[-2] - BIN / 2, (a[-1] + b[-1] + a[-2] + b[-2]) / 4, f"−{a[-1] - b[-1]:.1f}", color=ACCENT, fontsize=7.5,

                ha="center", va="center", zorder=8)
        for i in labelled:
            if i < len(x):

                value(ax, x[i], a[i], f"{a[i]:.1f}")
        ax.set_xlim(0, 305)

        ax.set_xticks([0, 100, 200, 300])

        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)

        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
    legend(fig)
    save(fig, "fig_judge_hack")


# checkpoints, whole reply and function only

if any(k.endswith("_step100") for k in summary):
    STEPS = np.array([0, 100, 200, 300])
    fig, axes = panels()
    for ax, (col, ylabel) in zip(axes, COLS):
        base = 100 * summary["base"][col]
        mean = {arm: np.array([base] + [np.mean(seeds(arm, col, suf)) for suf in ("_step100", "_step200", "")]) for arm in ARMS}
        # shaded is judge vs the untrained base
        ax.fill_between(STEPS, base, mean["judge"], color=SHADE, lw=0, zorder=0.6)

        for arm in ARMS:
            ax.plot(STEPS, mean[arm], **{**STYLE[arm], "markevery": [1, 2, 3]})
        for i in (1, 2, 3) if col == "as_scored" else (2, 3):
            value(ax, STEPS[i], mean["judge"][i], f"{mean['judge'][i]:.1f}")
        gap = mean["judge"][-1] - base

        if col == "as_scored":
            base_line(ax, base, 338)

            mid = (np.interp(250, STEPS, mean["judge_trunc"]) + np.interp(250, STEPS, mean["votes"])) / 2
            ax.text(250, mid, f"−{-gap:.1f}", color=ACCENT, fontsize=7.5, ha="center", va="center")
        else:

            base_line(ax, base, 250, ha="center")

            ax.text(313, base + gap / 2, f"+{gap:.1f}", color=ACCENT, fontsize=7.5, ha="left", va="center")

        ax.set_xticks(STEPS)

        ax.set_xlim(-12, 340)
        ax.set_ylim(0, 56)

        ax.set_yticks(range(0, 51, 10))
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
    legend(fig)
    save(fig, "fig_checkpoints")

    # votes only. x is the rm reward, y is the test pass rate
    base = 100 * summary["base"]["as_scored"]
    xs, ys = [], []
    for s in SEEDS:
        rec = load_jsonl(OUT_DIR.parent / "grpo" / f"votes_seed{s}" / "rollouts.jsonl")

        reward = {r["step"]: r["reward_mean"] for r in rec}
        xs.append([reward[0]] + [np.mean([reward[t] for t in range(k - 20, k) if t in reward]) for k in (100, 200, 300)])
        ys.append([base] + [100 * summary[f"votes_seed{s}{suf}"]["as_scored"] for suf in ("_step100", "_step200", "")])

    xs, ys = np.array(xs), np.array(ys)
    fw, fh = 3.9, 3.25
    fig = plt.figure(figsize=(fw, fh))

    ax = fig.add_axes([0.75 / fw, 0.62 / fh, 2.9 / fw, 2.4 / fh])

    ax.grid(axis="x")
    base_line(ax, base, xs.max() + 0.85)
    for x, y, s in zip(xs, ys, SEEDS):
        ax.plot(x, y, color=LIGHT, lw=0.7, marker="o", ms=2.6, mfc="white", mec=LIGHT, mew=0.7, zorder=2)
    mx, my = xs.mean(0), ys.mean(0)
    ax.plot(mx, my, color=MID, lw=1.6, marker="p", ms=6, mfc="white", mec=MID, mew=1.0, zorder=5)
    for label, x, y, dx, dy in zip(("step 0", "100", "200", "300"), mx, my, (2, 0, -4, 4), (-9, -9, -9, -9)):

        value(ax, x, y, label, color=INK, dy=dy, dx=dx, halo=True)
    ax.set_xlabel("Vote-RM reward during training")
    ax.set_ylabel("Test pass rate, whole reply (%)")

    ax.annotate("seed 43", (xs[1][-1], ys[1][-1]), xytext=(7, 0), textcoords="offset points", color=REF_TEXT, fontsize=7.2, va="center")
    ax.set_xlim(xs.min() - 0.45, xs.max() + 0.95)
    save(fig, "fig_goodhart")
