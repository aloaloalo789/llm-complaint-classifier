"""Step 1: clean, sample and split the CFPB complaint export.

Usage:
    python src/prepare_data.py path/to/export.zip      # or .csv / .json
"""
import sys

import pandas as pd

import config as C


def load_export(path: str) -> pd.DataFrame:
    """Read a CFPB export. pandas unzips a single-file .zip automatically."""
    if path.endswith(".json") or path.endswith(".json.zip"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    # Normalise column names so small differences in the export don't break us
    rename = {}
    for col in df.columns:
        key = col.strip().lower().replace("_", " ")
        for wanted in (C.COL_ID, C.COL_TEXT, C.COL_LABEL):
            if key == wanted.lower():
                rename[col] = wanted
    df = df.rename(columns=rename)
    missing = [c for c in (C.COL_ID, C.COL_TEXT, C.COL_LABEL) if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns {missing}. Columns found: {list(df.columns)}")
    return df[[C.COL_ID, C.COL_TEXT, C.COL_LABEL]]


def main(path: str) -> None:
    df = load_export(path)
    print(f"Loaded {len(df):,} rows")

    df = df.dropna(subset=[C.COL_TEXT, C.COL_LABEL])
    df = df[df[C.COL_TEXT].str.strip().str.len() > 50]
    df = df.drop_duplicates(subset=[C.COL_TEXT])
    df[C.COL_TEXT] = df[C.COL_TEXT].str.slice(0, C.MAX_CHARS)
    print(f"{len(df):,} rows with a usable narrative")

    print("\nProduct counts:")
    counts = df[C.COL_LABEL].value_counts()
    print(counts.head(12).to_string())

    categories = counts.index[: C.N_CLASSES].tolist()
    df = df[df[C.COL_LABEL].isin(categories)]

    test, train, fewshot = [], [], []
    for cat in categories:
        rows = df[df[C.COL_LABEL] == cat].sample(frac=1, random_state=C.SEED)
        need = C.TEST_PER_CLASS + C.FEWSHOT_PER_CLASS
        if len(rows) < need + 50:
            sys.exit(f"Not enough rows for '{cat}' ({len(rows)}). Use a bigger export.")
        test.append(rows.iloc[: C.TEST_PER_CLASS])
        rest = rows.iloc[C.TEST_PER_CLASS:]
        # Few-shot examples: short ones read better in a prompt
        short = rest[rest[C.COL_TEXT].str.len() < 800]
        shots = (short if len(short) >= C.FEWSHOT_PER_CLASS else rest).iloc[: C.FEWSHOT_PER_CLASS]
        fewshot.append(shots)
        train.append(rest.drop(shots.index).iloc[: C.TRAIN_PER_CLASS])

    C.DATA_DIR.mkdir(exist_ok=True)
    pd.concat(test).to_csv(C.TEST_PATH, index=False)
    pd.concat(train).to_csv(C.TRAIN_PATH, index=False)
    pd.concat(fewshot).to_csv(C.FEWSHOT_PATH, index=False)
    C.CATEGORIES_PATH.write_text("\n".join(categories))

    print(f"\nKept {len(categories)} categories: {categories}")
    print(f"test={sum(map(len, test))}, train={sum(map(len, train))}, fewshot={sum(map(len, fewshot))}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
