from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figures(final_model="Logistic regression"):
    Path("figures").mkdir(exist_ok=True)
    order = ["Poor", "Needs Improvement", "Average", "Good", "Excellent"]
    short = ["Poor", "Needs Impr.", "Average", "Good", "Excellent"]

    results = pd.read_csv("results/test_results.csv")
    comparison = results[results["model"] != "Majority class"].copy()
    comparison["label"] = comparison["model"].replace({
        "Checkpoint logistic regression": "Checkpoint logistic reg.",
        "Linear regression + cutoffs": "Linear reg. + cutoffs",
    })
    comparison = comparison.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        comparison["macro_f1"], comparison["label"],
        xerr=[
            comparison["macro_f1"] - comparison["f1_ci_low"],
            comparison["f1_ci_high"] - comparison["macro_f1"],
        ],
        fmt="o", color="#345b7e", capsize=4,
    )
    ax.set_xlabel("Test macro-F1 (95% teacher-bootstrap interval)")
    ax.set_title("Model comparison")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/test_comparison.png", dpi=200)
    plt.close(fig)

    cm = pd.read_csv("results/confusion_test.csv", index_col=0).loc[order, order]
    counts = cm.to_numpy()
    fractions = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            color = "white" if fractions[i, j] > 0.5 else "black"
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", color=color)
    ax.set_xticks(range(5), short, rotation=25, ha="right")
    ax.set_yticks(range(5), short)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{final_model}: test predictions")
    fig.tight_layout()
    fig.savefig("figures/confusion_test.png", dpi=200)
    plt.close(fig)

    weights = pd.read_csv("results/feature_weights.csv")
    positive = weights.nlargest(8, "excellent_weight")
    negative = weights[weights["excellent_weight"] < 0].nsmallest(3, "excellent_weight")
    selected = pd.concat([positive, negative]).sort_values("excellent_weight")
    colors = np.where(selected["excellent_weight"] >= 0, "#345b7e", "#b66a50")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(
        selected["feature"].str.replace("_", " "),
        selected["excellent_weight"], color=colors,
    )
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Coefficient for standardized feature")
    ax.set_title("Logistic regression weights for Excellent")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/feature_weights.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_figures()
