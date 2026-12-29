"""Write a fake CFPB-style export so the pipeline can be tested offline.

Usage:
    python tests/make_fake_data.py fake_export.zip
    python src/prepare_data.py fake_export.zip
Warning: prepare_data.py overwrites data/. Use a copy of the project for testing.
"""
import random
import sys

import pandas as pd

PRODUCTS = {
    "Credit reporting or other personal consumer reports": "credit report bureau dispute inaccurate item score",
    "Debt collection": "collector debt calls validation letter owed",
    "Credit card": "card charge statement interest rewards dispute",
    "Checking or savings account": "bank account deposit overdraft fee closed",
    "Mortgage": "mortgage escrow servicer loan payment home",
    "Student loan": "student loan servicer forbearance repayment plan",
}
FILLER = "the company did not help me and I called several times about this problem XXXX".split()


def main(path: str, per_class: int = 300) -> None:
    rng = random.Random(0)
    rows, cid = [], 1_000_000
    for product, words in PRODUCTS.items():
        for _ in range(per_class):
            cid += 1
            text = " ".join(rng.choices(words.split(), k=8) + rng.choices(FILLER, k=rng.randint(15, 60)))
            rows.append({"Complaint ID": cid, "Product": product, "Consumer complaint narrative": text})
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(path, index=False)
    print(f"Wrote {len(rows)} fake complaints to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake_export.zip")
