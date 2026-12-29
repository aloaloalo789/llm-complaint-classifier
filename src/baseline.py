"""Step 2: traditional ML baseline (TF-IDF + logistic regression).

Usage:
    python src/baseline.py
"""
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import config as C


def main() -> None:
    train = pd.read_csv(C.TRAIN_PATH)
    test = pd.read_csv(C.TEST_PATH)

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=4.0),
    )
    model.fit(train[C.COL_TEXT], train[C.COL_LABEL])

    start = time.perf_counter()
    preds = model.predict(test[C.COL_TEXT])
    probs = model.predict_proba(test[C.COL_TEXT]).max(axis=1)
    per_item = (time.perf_counter() - start) / len(test)

    C.RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame({
        C.COL_ID: test[C.COL_ID],
        "pred": preds,
        "confidence": probs.round(4),
        "latency_s": per_item,
    })
    out.to_csv(C.RESULTS_DIR / "preds_baseline.csv", index=False)
    acc = (out["pred"].values == test[C.COL_LABEL].values).mean()
    print(f"Baseline trained on {len(train)} rows. Test accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()
