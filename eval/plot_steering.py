"""Plot what steering does: specificity against the cost of buying it.

Reads the summary.csv that eval.py writes for the combined sample set and makes two figures per
method, one for whether the steering landed on the target family and one for what the sequences
gave up to get there. They are separate because the first on its own is not evidence: a sampler
pushed towards memorised training sequences of the target family scores perfectly on it, and
nearest_identity_median in the second figure is the control on that reading.

    uv run python eval/plot_steering.py

Settings are read from their names, the contract collect_samples.py already relies on:
`<FAMILY>_lambda<L>`, `<FAMILY>_omega<W>`, and `unguided` and `cfg_unguided` for the baselines.
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = {"AcyP": "tab:blue", "HPr": "tab:orange", "HU": "tab:green"}
CHANCE = 1 / len(FAMILIES)

# lambda and omega are not the same quantity, so the two methods never share an x axis: lambda
# scales a log-probability added to the token distribution, omega interpolates between two logit
# vectors, and omega = 1 is ordinary conditional sampling while lambda = 1 is nothing special.
#
# The third field is the scale the unguided baseline sits at, which differs for the same reason.
# Classifier guidance adds lambda times a log-probability, so lambda = 0 is the transformer alone.
# Classifier-free guidance samples cond + omega (cond - uncond), where omega = 0 is already ordinary
# conditional generation and omega = -1 cancels the conditional term and leaves the unconditional
# model. That is the value its unguided set belongs at.
METHODS = {"guided": ("lambda", "unguided", 0.0, "Classifier guidance"),
           "cfg":    ("omega", "cfg_unguided", -1.0, "Classifier-free guidance")}

# The two yardsticks every cost panel is read against. control_real is held-out protein, what a
# perfect generator lands on. control_shuffled is the same residues in a random order, so it keeps
# the amino acid composition and destroys everything else: the gap between the two lines is how
# much of a metric is about being a protein at all rather than about having plausible residues.
CONTROLS = {"control_real": ("k", "--", "real (held out)"),
            "control_shuffled": ("grey", ":", "shuffled")}

COST = {"frac_valid": "Fraction valid",
        "frac_unique": "Fraction unique in set",
        "nearest_identity_median": "Median identity to nearest\ntraining sequence",
        "mean_pairwise_identity": "Mean pairwise identity\nwithin set",
        "mean_plddt": "Mean pLDDT"}

STEERED = re.compile(r"^(\w+)_(lambda|omega)([0-9.]+)$")


def steering_table(summary):
    """One row per (method, family, scale), with the unguided baseline filled in as scale 0.

    The baseline is one set rather than three, since without a target there is nothing to aim at,
    so it is copied onto all three curves and they fan out from a shared anchor. eval.py leaves
    frac_nearest_is_target empty there, because the set's `family` is "none", so it is recovered as
    the baseline's own frac_nearest_<family>: agreement with a target when nothing was aimed.

    The anchors go in after the real rows and duplicates are dropped, so a method that already has
    a scale of 0 of its own keeps it. Classifier-free guidance does, since omega = 0 is a point in
    its sweep rather than the absence of one.
    """
    rows = [{**row, "family": m[1], "scale": float(m[3]),
             "method": "guided" if m[2] == "lambda" else "cfg"}
            for setting, row in summary.iterrows() if (m := STEERED.match(str(setting)))]

    rows += [{**summary.loc[baseline], "method": method, "family": family, "scale": anchor,
              "frac_nearest_is_target": summary.at[baseline, f"frac_nearest_{family}"]}
             for method, (_, baseline, anchor, _) in METHODS.items() if baseline in summary.index
             for family in FAMILIES]

    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("no steered settings here, expected names like AcyP_lambda1.0")
    return (table.drop_duplicates(["method", "family", "scale"])
                 .sort_values(["family", "scale"]))


def finish(fig, ax, scales, label, title, path):
    """The parts both figures end with: rank-spaced x axis, a title, and the file.

    The scales are plotted against their rank rather than their value. A linear axis crushes 0, 0.5
    1 and 2 into the left margin, which is where the interesting behaviour is, and a log axis
    cannot take the zero the baseline sits on. Even spacing costs the reader the unequal gaps,
    which the tick labels give back.
    """
    for one in ax:
        one.set(xticks=range(len(scales)), xticklabels=[f"{s:g}" for s in scales], xlabel=label,
                xlim=(-0.25, len(scales) - 0.75))
        one.grid(alpha=0.25, lw=0.5)
        one.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def target_figure(table, scales, scale_name, title, path):
    """Where the probability mass went, one panel per target family.

    The solid line of each panel is the agreement with that panel's target, so the three together
    already carry the headline number and a fourth panel collecting the solid lines would say it
    twice. main() prints those values instead, to be quoted in the text.
    """
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(10.8, 3.8), sharey=True)

    for ax, target in zip(axes, FAMILIES):
        group = table[table["family"] == target]
        x = [scales.index(scale) for scale in group["scale"]]
        for other, color in FAMILIES.items():
            ax.plot(x, group[f"frac_nearest_{other}"], lw=1.8, color=color, label=other,
                    ls="-" if other == target else "--", marker="o" if other == target else None)
        ax.axhline(CHANCE, ls=":", c="grey", lw=1)
        ax.set_title(f"Steered towards {target}")
    axes[0].set_ylabel("Fraction whose nearest\ntraining sequence is of that family")
    axes[0].legend(title="Nearest family", frameon=False, fontsize=8)

    finish(fig, axes, scales, scale_name,
           f"{title}: steering strength against family specificity", path)


def cost_figure(table, controls, scales, scale_name, title, path):
    """What the specificity cost, between the two controls.

    Both controls are on every panel, because a median identity of 0.4 means nothing until you know
    that real held-out protein scores 0.70 and shuffled protein scores 0.25. A curve read against
    those two lines is the only reading of these metrics that says anything.
    """
    panels = [metric for metric in COST if table.get(metric) is not None
              and table[metric].notna().any()]
    nrows = -(-len(panels) // 2)
    fig, axes = plt.subplots(nrows, 2, figsize=(8.8, 3.6 * nrows))
    axes = axes.ravel()

    for ax, metric in zip(axes, panels):
        for family, color in FAMILIES.items():
            group = table[table["family"] == family]
            ax.plot([scales.index(scale) for scale in group["scale"]], group[metric],
                    lw=1.8, marker="o", color=color, label=family)
        for name, (color, style, legend) in CONTROLS.items():
            if name in controls.index and pd.notna(controls.at[name, metric]):
                ax.axhline(controls.at[name, metric], c=color, ls=style, lw=1, label=legend)
        ax.set_ylabel(COST[metric])
        if metric != "mean_plddt":
            ax.set_ylim(0, 1.02)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)

    finish(fig, axes[:len(panels)], scales, scale_name,
           f"{title}: what the steering costs", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", default=str(ROOT / "results/eval/validation/summary.csv"))
    parser.add_argument("--out", default=str(ROOT / "results/figures/steering"))
    args = parser.parse_args()

    summary = pd.read_csv(args.summary, index_col="setting")
    table = steering_table(summary)
    controls = summary.reindex(CONTROLS)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for method, (scale_name, _, _, title) in METHODS.items():
        part = table[table["method"] == method]
        if part.empty:
            print(f"skipping {method}: not in the summary")
            continue
        scales = sorted(part["scale"].unique())
        target_figure(part, scales, scale_name, title, out / f"{method}_target.png")
        cost_figure(part, controls, scales, scale_name, title, out / f"{method}_cost.png")
        print(f"wrote {method}_target.png and {method}_cost.png")

    wide = table.pivot_table(index=["method", "scale"], columns="family",
                             values="frac_nearest_is_target")
    print(f"\nfrac_nearest_is_target\n{wide.to_string(float_format=lambda v: f'{v:.3f}')}")


if __name__ == "__main__":
    main()
