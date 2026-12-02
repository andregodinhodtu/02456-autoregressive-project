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
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FAMILIES = {"AcyP": "tab:blue", "HPr": "tab:orange", "HU": "tab:green"}

# lambda and omega are not the same quantity, so the two methods never share an x axis: lambda
# scales a log-probability added to the token distribution, omega interpolates between two logit
# vectors, and omega = 1 is ordinary conditional sampling while lambda = 1 is nothing special.
METHODS = {"guided": ("lambda", "unguided", "Classifier guidance"),
           "cfg":    ("omega", "cfg_unguided", "Classifier-free guidance")}

COST = [("frac_valid", "Fraction valid"),
        ("frac_unique", "Fraction unique in set"),
        ("nearest_identity_median", "Median identity to nearest\ntraining sequence"),
        ("mean_pairwise_identity", "Mean pairwise identity\nwithin set"),
        ("mean_plddt", "Mean pLDDT")]

STEERED = re.compile(r"^(\w+)_(lambda|omega)([0-9.]+)$")


def steering_table(summary):
    """One row per (method, family, scale), with the unguided baseline filled in as scale 0.

    The baseline is one set rather than three, since without a target there is nothing to aim at,
    so it is copied onto all three curves and they fan out from a shared anchor. eval.py leaves
    frac_nearest_is_target empty there, because the set's `family` is "none", so it is recovered as
    the baseline's own frac_nearest_<family>: agreement with a target when nothing was aimed.
    """
    rows = []
    for setting, row in summary.iterrows():
        if match := STEERED.match(str(setting)):
            family, kind, scale = match.groups()
            rows.append({**row, "family": family, "scale": float(scale),
                         "method": "guided" if kind == "lambda" else "cfg"})

    have = {(r["method"], r["family"], r["scale"]) for r in rows}
    for method, (_, baseline, _) in METHODS.items():
        if baseline in summary.index:
            row = summary.loc[baseline]
            rows += [{**row, "method": method, "family": family, "scale": 0.0,
                      "frac_nearest_is_target": row[f"frac_nearest_{family}"]}
                     for family in FAMILIES if (method, family, 0.0) not in have]

    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("no steered settings here, expected names like AcyP_lambda1.0")
    return table.sort_values(["family", "scale"])


def wilson(fraction, n, z=1.96):
    """A 95% interval for a fraction of n, so a difference can be told from sampling noise.

    256 sequences put about 0.03 of standard error on a fraction near a half, wide enough that
    neighbouring scales trade places for no reason. Wilson rather than the normal approximation
    because these fractions reach 0 and 1, where the normal interval leaves the scale.
    """
    centre = (fraction + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def axis(ax, scales, label):
    """Scales against their rank, labelled with their values.

    A linear axis crushes 0, 0.5, 1 and 2 into the left margin, which is where the interesting
    behaviour is, and a log axis cannot take the zero the baseline sits on. Even spacing costs the
    reader the unequal gaps, which the tick labels give back.
    """
    ax.set(xticks=range(len(scales)), xticklabels=[f"{s:g}" for s in scales], xlabel=label,
           xlim=(-0.25, len(scales) - 0.75))
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def target_figure(table, scale_name, title, path):
    """Where the probability mass went: one panel per target family, then the headline number."""
    scales = sorted(table["scale"].unique())
    x = lambda group: [scales.index(s) for s in group["scale"]]
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.8), sharey=True)

    for ax, target in zip(axes, FAMILIES):
        group = table[table["family"] == target]
        for other, color in FAMILIES.items():
            ax.plot(x(group), group[f"frac_nearest_{other}"], lw=1.8, color=color, label=other,
                    ls="-" if other == target else "--", marker="o" if other == target else None)
        ax.axhline(1 / len(FAMILIES), ls=":", c="grey", lw=1)
        ax.set_title(f"Steered towards {target}")
        axis(ax, scales, scale_name)
    axes[0].set_ylabel("Fraction whose nearest\ntraining sequence is of that family")
    axes[0].legend(title="Nearest family", frameon=False, fontsize=8)

    ax = axes[-1]
    for family, color in FAMILIES.items():
        group = table[table["family"] == family]
        ax.plot(x(group), group["frac_nearest_is_target"], lw=1.8, marker="o", color=color,
                label=family)
        low, high = zip(*[wilson(row["frac_nearest_is_target"], row["n_sequences"])
                          for _, row in group.iterrows()])
        ax.fill_between(x(group), low, high, color=color, alpha=0.15, lw=0)
    ax.axhline(1 / len(FAMILIES), ls=":", c="grey", lw=1, label="chance")
    ax.set_title("Agreement with the target")
    axis(ax, scales, scale_name)
    ax.legend(title="Target", frameon=False, fontsize=8)

    fig.suptitle(f"{title}: steering strength against family specificity")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cost_figure(table, real, scale_name, title, path):
    """What the specificity cost. control_real is on every panel, because a median identity of 0.4
    means nothing until you know what real held-out protein scores."""
    panels = [(metric, label) for metric, label in COST if table[metric].notna().any()]
    scales = sorted(table["scale"].unique())
    fig, axes = plt.subplots(-(-len(panels) // 2), 2, figsize=(8.8, 3.6 * -(-len(panels) // 2)))
    axes = axes.ravel()

    for ax, (metric, label) in zip(axes, panels):
        for family, color in FAMILIES.items():
            group = table[table["family"] == family]
            ax.plot([scales.index(s) for s in group["scale"]], group[metric], lw=1.8, marker="o",
                    color=color, label=family)
        if np.isfinite(real.get(metric, np.nan)):
            ax.axhline(real[metric], c="k", ls="--", lw=1, label="real (held out)")
        ax.set_ylabel(label)
        if metric != "mean_plddt":
            ax.set_ylim(0, 1.02)
        axis(ax, scales, scale_name)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)

    fig.suptitle(f"{title}: what the steering costs")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", default=str(ROOT / "results/eval/validation/summary.csv"))
    parser.add_argument("--out", default=str(ROOT / "results/figures/steering"))
    args = parser.parse_args()

    summary = pd.read_csv(args.summary, index_col="setting")
    summary = summary.reindex(columns=summary.columns.union([metric for metric, _ in COST]))
    table = steering_table(summary)
    real = summary.loc["control_real"] if "control_real" in summary.index else pd.Series(dtype=float)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for method, (scale_name, _, title) in METHODS.items():
        part = table[table["method"] == method]
        if part.empty:
            print(f"skipping {method}: not in the summary")
            continue
        target_figure(part, scale_name, title, out / f"{method}_target.png")
        cost_figure(part, real, scale_name, title, out / f"{method}_cost.png")
        print(f"wrote {method}_target.png and {method}_cost.png")

    wide = table.pivot_table(index=["method", "scale"], columns="family",
                             values="frac_nearest_is_target")
    print(f"\nfrac_nearest_is_target\n{wide.to_string(float_format=lambda v: f'{v:.3f}')}")


if __name__ == "__main__":
    main()