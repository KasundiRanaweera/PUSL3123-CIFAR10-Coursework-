"""
Report figures and tables for PUSL3123 Assessment 1.

Builds every report chart from the saved results in results/*.json, so the
numbers in the report always match the notebooks. Run it from the repo root
(or the Colab working folder) after any experiment:

    python src/make_figures.py

Figures go to figures/report/ and tables to results/report_tables.md.
Charts for experiments that have not been run yet are skipped.

Run names it expects (set by save_results in each notebook):
    Ex1: ex1_mlp
    Ex2: ex2_cnn                      (also the baseline for Ex3 and Ex4)
    Ex3: ex3_dropout, ex3_augmentation, ex3_combined (optional)
    Ex4: ex4_baseline (32, 64 filters, two conv layers), plus
         ex4_width_<filters in conv 1>, e.g. ex4_width_16, ex4_width_64, ex4_width_128
         ex4_depth_<number of conv layers>, e.g. ex4_depth_1, ex4_depth_3, ex4_depth_4
"""

import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
OUT_DIR = os.path.join("figures", "report")

# Colour-blind-safe categorical colours, always used in this order
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED = "#1f1f1e", "#6b6a65"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def load_runs():
    """Returns {run name: saved record} for every results/*.json file."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        with open(path) as f:
            record = json.load(f)
        runs[record.get("run", os.path.basename(path)[:-5])] = record
    return runs


def save(fig, name):
    """Saves a figure to figures/report/ and closes it."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", path)


def label_end(ax, x, y, text, colour):
    """Writes a short label just after the last point of a line."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)


def bar_labels(ax, bars, fmt="{:.1f}"):
    """Writes each bar's value just above it (or below it for a negative bar)."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(fmt.format(height),
                    (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)


# ---------------------------------------------------------------------------
# Learning curves (one model)
# ---------------------------------------------------------------------------
def learning_curves(record, title, filename):
    """Training vs validation loss and accuracy, with the epoch of lowest validation loss marked."""
    h = record["history"]
    epochs = list(range(1, len(h["train_loss"]) + 1))
    best = min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i]) + 1

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, train, val, ylabel in [
        (ax_loss, h["train_loss"], h["val_loss"], "Cross-entropy loss"),
        (ax_acc, h["train_acc"], h["val_acc"], "Accuracy (%)"),
    ]:
        ax.plot(epochs, train, color=BLUE, marker="o", markersize=3, label="Training")
        ax.plot(epochs, val, color=ORANGE, marker="s", markersize=3, linestyle="--", label="Validation")
        label_end(ax, epochs[-1], train[-1], "Training", BLUE)
        label_end(ax, epochs[-1], val[-1], "Validation", ORANGE)
        ax.axvline(best, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.5, epochs[-1] + 4)
        ax.set_xticks([e for e in epochs if e == 1 or e % 5 == 0])

    ax_loss.set_ylim(bottom=0)
    ax_acc.set_ylim(0, 100)
    ax_loss.annotate(f"Lowest validation loss\n(epoch {best})", (best, h["val_loss"][best - 1]),
                     xytext=(10, 30), textcoords="offset points", fontsize=8, color=MUTED,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    ax_loss.set_title("Loss")
    ax_acc.set_title("Accuracy")
    ax_acc.legend(loc="lower right")
    fig.suptitle(title, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, filename)


# ---------------------------------------------------------------------------
# Ex2: MLP vs CNN
# ---------------------------------------------------------------------------
def mlp_vs_cnn(mlp, cnn):
    """Validation loss curves, accuracies and parameter counts of the MLP and CNN."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1.2, 0.8]})

    ax = axes[0]
    for record, name, colour, style in [(mlp, "MLP", BLUE, "-"), (cnn, "CNN", ORANGE, "--")]:
        val = record["history"]["val_loss"]
        epochs = list(range(1, len(val) + 1))
        ax.plot(epochs, val, color=colour, linestyle=style, marker="o", markersize=3, label=name)
        label_end(ax, epochs[-1], val[-1], name, colour)
    ax.set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.set_xlim(0.5, len(val) + 4)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left")

    ax = axes[1]
    metrics = [("train_acc", "Training"), ("val_acc", "Validation"), ("test_acc", "Test")]
    width = 0.36
    x = range(len(metrics))
    b1 = ax.bar([i - width / 2 - 0.01 for i in x], [mlp[m] for m, _ in metrics], width, color=BLUE, label="MLP")
    b2 = ax.bar([i + width / 2 + 0.01 for i in x], [cnn[m] for m, _ in metrics], width, color=ORANGE, label="CNN")
    bar_labels(ax, b1)
    bar_labels(ax, b2)
    ax.set_xticks(list(x))
    ax.set_xticklabels([name for _, name in metrics])
    ax.set(title="Final accuracy", ylabel="Accuracy (%)", ylim=(0, 105))
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    bars = ax.bar(["MLP", "CNN"], [mlp["parameters"], cnn["parameters"]], color=[BLUE, ORANGE], width=0.55)
    bar_labels(ax, bars, fmt="{:,.0f}")
    # Log scale, so the much smaller CNN bar is still visible next to the MLP's
    ax.set_yscale("log")
    ax.set(title="Trainable parameters (log scale)", ylabel="Parameters")
    ax.set_ylim(1e4, max(mlp["parameters"], cnn["parameters"]) * 4)
    ax.grid(axis="x", visible=False)

    fig.suptitle("Exercise 2: MLP vs CNN", fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "ex2_mlp_vs_cnn.png")


# ---------------------------------------------------------------------------
# Ex3: regularisation
# ---------------------------------------------------------------------------
EX3_RUNS = [("ex2_cnn", "Baseline"), ("ex3_dropout", "Dropout"),
            ("ex3_augmentation", "Augmentation"), ("ex3_combined", "Dropout +\naugmentation")]


def regularisation(runs):
    """Training vs test accuracy and the gap between them, for each technique."""
    present = [(r, name) for r, name in EX3_RUNS if r in runs]
    names = [name for _, name in present]
    train = [runs[r]["train_acc"] for r, _ in present]
    test = [runs[r]["test_acc"] for r, _ in present]
    gap = [runs[r]["gap"] for r, _ in present]

    fig, (ax_acc, ax_gap) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    width = 0.36
    x = list(range(len(present)))
    b1 = ax_acc.bar([i - width / 2 - 0.01 for i in x], train, width, color=BLUE, label="Training accuracy")
    b2 = ax_acc.bar([i + width / 2 + 0.01 for i in x], test, width, color=ORANGE, label="Test accuracy")
    bar_labels(ax_acc, b1)
    bar_labels(ax_acc, b2)
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(names)
    ax_acc.set(title="Training and test accuracy", ylabel="Accuracy (%)", ylim=(0, 110))
    ax_acc.legend(loc="upper right", ncol=2)
    ax_acc.grid(axis="x", visible=False)

    bars = ax_gap.bar(x, gap, color=BLUE, width=0.55)
    bar_labels(ax_gap, bars)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels(names, fontsize=9)
    ax_gap.set(title="Generalisation gap (training − test)", ylabel="Percentage points")
    ax_gap.set_ylim(min(0, min(gap)) * 1.4 - 0.5, max(gap) * 1.2)
    ax_gap.axhline(0, color=MUTED, linewidth=1)
    ax_gap.grid(axis="x", visible=False)

    fig.suptitle("Exercise 3: effect of regularisation on the CNN", fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "ex3_regularisation.png")

    # Validation loss of every technique, to show how each one changes overfitting
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for (r, name), colour, style in zip(present, [BLUE, ORANGE, AQUA, YELLOW], ["-", "--", "-.", ":"]):
        val = runs[r]["history"]["val_loss"]
        epochs = list(range(1, len(val) + 1))
        ax.plot(epochs, val, color=colour, linestyle=style, marker="o", markersize=3,
                label=name.replace("\n", " "))
    ax.set(title="Exercise 3: validation loss by epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(bottom=0)
    # The curves sit above 0.6, so the empty lower part of the plot holds the legend
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    save(fig, "ex3_validation_loss.png")


# ---------------------------------------------------------------------------
# Ex4: width and depth
# ---------------------------------------------------------------------------
def width_depth(runs):
    """Validation accuracy, final training loss and parameters against width and depth."""
    groups = {}
    for kind in ("width", "depth"):
        points = []
        for r, record in runs.items():
            match = re.fullmatch(rf"ex4_{kind}_(\d+)", r)
            if match:
                points.append((int(match.group(1)), record))
        if "ex4_baseline" in runs:  # the baseline is the middle point of both series
            points.append((32 if kind == "width" else 2, runs["ex4_baseline"]))
        groups[kind] = sorted(points, key=lambda p: p[0])

    panels = [("val_acc", "Validation accuracy (%)"), ("train_loss", "Final training loss"),
              ("parameters", "Trainable parameters")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for row, (kind, xlabel, colour) in enumerate([
        ("width", "Filters in the first conv layer", BLUE),
        ("depth", "Number of conv layers", ORANGE),
    ]):
        points = groups[kind]
        for col, (metric, ylabel) in enumerate(panels):
            ax = axes[row, col]
            if not points:
                ax.text(0.5, 0.5, f"No {kind} results yet", ha="center", va="center",
                        transform=ax.transAxes, color=MUTED)
                ax.set_axis_off()
                continue
            xs = [p[0] for p in points]
            ys = [p[1][metric] for p in points]
            ax.plot(xs, ys, color=colour, marker="o", markersize=6)
            for xv, yv in zip(xs, ys):
                text = f"{yv:,.0f}" if metric == "parameters" else f"{yv:.2f}" if metric == "train_loss" else f"{yv:.1f}"
                ax.annotate(text, (xv, yv), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
            if kind == "width":
                ax.set_xscale("log", base=2)  # each width step doubles the filters
            ax.set_xticks(xs)
            ax.set_xticklabels([str(x) for x in xs])
            ax.minorticks_off()
            ax.set(xlabel=xlabel, ylabel=ylabel)
            if metric == "parameters" and kind == "width":
                ax.set_yscale("log")  # the widest model has about 18 times the parameters of the narrowest
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.margins(y=0.2)
        axes[row, 0].set_title(f"{kind.capitalize()}: validation accuracy")
        axes[row, 1].set_title(f"{kind.capitalize()}: training loss")
        axes[row, 2].set_title(f"{kind.capitalize()}: parameters")

    fig.suptitle("Exercise 4: effect of CNN width and depth", fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, "ex4_width_depth.png")


# ---------------------------------------------------------------------------
# Results tables for the report
# ---------------------------------------------------------------------------
def tables(runs):
    """Writes results/report_tables.md with the numbers for every run."""
    lines = ["# Results tables", "",
             "Generated by `src/make_figures.py` from `results/*.json`. Copy numbers into the report from here.", "",
             "| Run | Exercise | Parameters | Train acc (%) | Val acc (%) | Test acc (%) | Gap (pts) | Train loss | Val loss | Time (min) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r, rec in sorted(runs.items()):
        lines.append(f"| `{r}` | {rec['exercise']} | {rec['parameters']:,} | {rec['train_acc']:.2f} | "
                     f"{rec['val_acc']:.2f} | {rec['test_acc']:.2f} | {rec['gap']:.2f} | "
                     f"{rec['train_loss']:.4f} | {rec['val_loss']:.4f} | {rec['train_time_s'] / 60:.1f} |")
    lines += ["", "Lowest validation loss per run:", ""]
    for r, rec in sorted(runs.items()):
        val = rec["history"]["val_loss"]
        best = min(range(len(val)), key=lambda i: val[i])
        lines.append(f"* `{r}`: epoch {best + 1} ({val[best]:.4f}); final epoch {len(val)} ({val[-1]:.4f})")
    with open(os.path.join(RESULTS_DIR, "report_tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved", os.path.join(RESULTS_DIR, "report_tables.md"))


def main():
    runs = load_runs()
    if not runs:
        print("No results found in results/. Run a notebook first.")
        return
    print("Found runs:", ", ".join(sorted(runs)))

    names = {"ex1_mlp": "Exercise 1: MLP learning curves", "ex2_cnn": "Exercise 2: CNN learning curves",
             "ex3_dropout": "Exercise 3: CNN with dropout", "ex3_augmentation": "Exercise 3: CNN with data augmentation",
             "ex3_combined": "Exercise 3: CNN with dropout and augmentation"}
    for run, title in names.items():
        if run in runs:
            learning_curves(runs[run], title, f"{run}_curves.png")

    if "ex1_mlp" in runs and "ex2_cnn" in runs:
        mlp_vs_cnn(runs["ex1_mlp"], runs["ex2_cnn"])
    else:
        print("Skipped MLP vs CNN (needs ex1_mlp and ex2_cnn)")

    if "ex2_cnn" in runs and any(r in runs for r, _ in EX3_RUNS[1:]):
        regularisation(runs)
    else:
        print("Skipped Exercise 3 charts (needs ex3 results)")

    if any(r.startswith("ex4_") for r in runs):
        width_depth(runs)
    else:
        print("Skipped Exercise 4 charts (needs ex4 results)")

    tables(runs)


if __name__ == "__main__":
    main()
