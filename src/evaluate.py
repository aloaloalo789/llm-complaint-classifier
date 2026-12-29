"""Step 5: compare baseline, zero-shot and few-shot on the same test set.

Writes to results/:
    summary.md            main table, bootstrap intervals, per-class F1, calibration
    confusion_<name>.png  one confusion matrix per method
    error_review.csv      random LLM mistakes to label by hand

Usage:
    python src/evaluate.py                    # uses the default model
    python src/evaluate.py --model llama3.1:8b
"""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def macro_f1(y_true, y_pred, labels):
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


def load_methods(test: pd.DataFrame, model_tag: str) -> dict[str, pd.DataFrame]:
    """Return {method name: predictions aligned to the test set}."""
    methods = {}
    base_path = C.RESULTS_DIR / "preds_baseline.csv"
    if base_path.exists():
        methods["baseline"] = pd.read_csv(base_path)
    for mode in ("zero", "few"):
        path = C.RESULTS_DIR / f"llm_{mode}_{model_tag}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            methods[f"llm_{mode}"] = pd.DataFrame(rows).rename(columns={"id": C.COL_ID})

    aligned = {}
    for name, df in methods.items():
        merged = test[[C.COL_ID, C.COL_TEXT, C.COL_LABEL]].merge(
            df.drop(columns=["label"], errors="ignore"), on=C.COL_ID, how="left"
        )
        n_missing = merged["pred"].isna().sum()
        if n_missing:
            print(f"Skipping {name}: {n_missing} test rows have no prediction yet")
            continue
        aligned[name] = merged
    return aligned


def bootstrap_diff(y, pred_a, pred_b, labels, n, rng):
    """Paired bootstrap of macro-F1(a) - macro-F1(b). Returns (diff, low, high)."""
    idx_all = np.arange(len(y))
    diffs = []
    for _ in range(n):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        diffs.append(macro_f1(y[idx], pred_a[idx], labels) - macro_f1(y[idx], pred_b[idx], labels))
    point = macro_f1(y, pred_a, labels) - macro_f1(y, pred_b, labels)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return point, low, high


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.DEFAULT_MODEL)
    ap.add_argument("--mock", action="store_true", help="evaluate the mock run")
    args = ap.parse_args()
    model_tag = "mock" if args.mock else args.model.replace(":", "-").replace("/", "-")

    categories = C.CATEGORIES_PATH.read_text().splitlines()
    test = pd.read_csv(C.TEST_PATH)
    methods = load_methods(test, model_tag)
    if not methods:
        raise SystemExit("No predictions found. Run baseline.py / llm_classify.py first.")

    rng = np.random.default_rng(C.SEED)
    y = test[C.COL_LABEL].to_numpy()
    lines = [f"# Results ({model_tag})", "", f"Test set: {len(test)} complaints, {len(categories)} categories.", ""]

    # 1. Main table
    lines += ["## Overall", "",
              "| Method | Accuracy | Macro-F1 | Invalid outputs | Mean latency (s) | p95 latency (s) | Avg tokens in / out |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, df in methods.items():
        pred = df["pred"].to_numpy()
        invalid = int((pred == "INVALID").sum())
        lat = df["latency_s"].astype(float)
        tokens = "n/a"
        if "prompt_tokens" in df:
            tokens = f"{df['prompt_tokens'].mean():.0f} / {df['output_tokens'].mean():.0f}"
        lines.append(
            f"| {name} | {accuracy_score(y, pred):.3f} | {macro_f1(y, pred, categories):.3f} | {invalid} "
            f"| {lat.mean():.3f} | {lat.quantile(0.95):.3f} | {tokens} |"
        )

    # 2. Bootstrap comparisons
    pairs = [("llm_zero", "baseline"), ("llm_few", "baseline"), ("llm_few", "llm_zero")]
    pairs = [(a, b) for a, b in pairs if a in methods and b in methods]
    if pairs:
        lines += ["", f"## Macro-F1 differences ({C.N_BOOTSTRAP} paired bootstrap resamples)", "",
                  "| Comparison | Difference | 95% interval | Clear difference? |", "| --- | --- | --- | --- |"]
        for a, b in pairs:
            d, lo, hi = bootstrap_diff(y, methods[a]["pred"].to_numpy(), methods[b]["pred"].to_numpy(),
                                       categories, C.N_BOOTSTRAP, rng)
            clear = "yes" if lo > 0 or hi < 0 else "no (interval includes 0)"
            lines.append(f"| {a} vs {b} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {clear} |")

    # 3. Per-class F1
    lines += ["", "## F1 by category", "", "| Category | " + " | ".join(methods) + " |",
              "| --- |" + " --- |" * len(methods)]
    per_class = {name: f1_score(y, df["pred"], labels=categories, average=None, zero_division=0)
                 for name, df in methods.items()}
    for i, cat in enumerate(categories):
        lines.append(f"| {cat} | " + " | ".join(f"{per_class[m][i]:.3f}" for m in methods) + " |")

    # 4. Calibration: is a confident answer more often right?
    bins = [0, 0.5, 0.7, 0.9, 1.0001]
    for name, df in methods.items():
        if df["confidence"].isna().all():
            continue
        valid = df.dropna(subset=["confidence"]).copy()
        valid["correct"] = valid["pred"] == valid[C.COL_LABEL]
        valid["bin"] = pd.cut(valid["confidence"].astype(float), bins, right=False)
        table = valid.groupby("bin", observed=False)["correct"].agg(["count", "mean"])
        lines += ["", f"## Calibration: {name}", "", "| Stated confidence | Count | Actual accuracy |",
                  "| --- | --- | --- |"]
        for interval, row in table.iterrows():
            acc = f"{row['mean']:.3f}" if row["count"] else "-"
            lines.append(f"| {interval.left:.1f}–{min(interval.right, 1):.1f} | {int(row['count'])} | {acc} |")

    # 5. Confusion matrices
    short = [c[:28] + "…" if len(c) > 28 else c for c in categories]
    for name, df in methods.items():
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            y, df["pred"], labels=categories, display_labels=short, ax=ax,
            cmap="Blues", colorbar=False, xticks_rotation=45,
        )
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        ax.set_title(f"Confusion matrix: {name}")
        fig.tight_layout()
        fig.savefig(C.RESULTS_DIR / f"confusion_{name}.png", dpi=150)
        plt.close(fig)

    # 6. Error sample for manual review (from the best LLM method)
    llm_names = [m for m in ("llm_few", "llm_zero") if m in methods]
    if llm_names:
        df = methods[llm_names[0]]
        errors = df[df["pred"] != df[C.COL_LABEL]]
        sample = errors.sample(n=min(C.N_ERROR_REVIEW, len(errors)), random_state=C.SEED)
        sample = sample[[C.COL_ID, C.COL_LABEL, "pred", "confidence", "reason", C.COL_TEXT]].copy()
        sample["error_type"] = ""  # fill by hand: model_wrong / label_wrong / ambiguous
        sample.to_csv(C.RESULTS_DIR / "error_review.csv", index=False)
        lines += ["", f"## Error review", "",
                  f"{len(sample)} random mistakes from {llm_names[0]} saved to error_review.csv. "
                  "Label each as model_wrong, label_wrong or ambiguous."]

    (C.RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
