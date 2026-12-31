# Can an LLM beat a classical baseline at classifying consumer complaints?

A small, honest evaluation: I compared zero- and few-shot classification by a hosted LLM (Gemini 3.5 Flash Lite) with a TF-IDF + logistic regression baseline on public financial-services complaints from the CFPB, and asked whether the LLM is worth using.

**Short answer:** few-shot prompting beat the baseline by a margin that holds up under bootstrap testing (macro-F1 0.903 vs. 0.860). Zero-shot did not. Most of the remaining "errors" are label noise or genuinely ambiguous complaints, not model mistakes, so the bigger lever now is the category design rather than a bigger model.

## Data

- Source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), export covering 15 January to February 2026
- 1,038,383 complaints, of which 31,260 have a consumer narrative
- The 6 most common products were kept: Debt collection; Checking or savings account; Credit card; Money transfer, virtual currency, or money service; Mortgage; Vehicle loan or lease
- Narratives are truncated to 2,000 characters
- Splits: test set of 300 (50 per class); training set of 6,000 (up to 1,000 per class, used only by the baseline); 12 few-shot examples (2 per class, taken from the training set)
- The label is the product the consumer chose when filing, so it is noisy (see Error analysis)

## Methods

| Method | How it works |
| --- | --- |
| Baseline | TF-IDF features + logistic regression, trained on the 6,000 training complaints |
| Zero-shot LLM | Gemini 3.5 Flash Lite with the 6 category names and short instructions; the response schema restricts the answer to one of the 6 categories and asks for a confidence score and a one-line reason |
| Few-shot LLM | Same as zero-shot, plus 12 labelled examples in the system prompt |

The prompt was tuned on 20 training complaints only, then frozen before the test set was run.

## Results

Test set: 300 complaints, 6 categories.

| Method | Accuracy | Macro-F1 | Mean latency (s) | p95 latency (s) | Avg tokens in / out |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.860 | 0.860 | 0.001 | 0.001 | n/a |
| Zero-shot LLM | 0.873 | 0.874 | 3.28 | 9.94 | 350 / 48 |
| Few-shot LLM | 0.903 | 0.903 | 2.81 | 7.48 | 1,668 / 47 |

No method produced an invalid category.

**Are the differences real?** Paired bootstrap on macro-F1, 1,000 resamples:

| Comparison | Difference | 95% interval | Clear difference? |
| --- | --- | --- | --- |
| Zero-shot vs. baseline | +0.014 | [−0.022, +0.049] | No |
| Few-shot vs. baseline | +0.043 | [+0.006, +0.081] | Yes |
| Few-shot vs. zero-shot | +0.029 | [+0.007, +0.051] | Yes |

**F1 by category:**

| Category | Baseline | Zero-shot | Few-shot |
| --- | --- | --- | --- |
| Debt collection | 0.902 | 0.922 | 0.931 |
| Checking or savings account | 0.752 | 0.779 | 0.838 |
| Credit card | 0.812 | 0.826 | 0.826 |
| Money transfer, virtual currency, or money service | 0.835 | 0.809 | 0.893 |
| Mortgage | 0.909 | 0.950 | 0.959 |
| Vehicle loan or lease | 0.949 | 0.959 | 0.970 |

![Few-shot confusion matrix](results/confusion_llm_few.png)

Few-shot helped most where the categories overlap: Checking or savings account (+0.06 over zero-shot) and Money transfer (+0.08).

**Calibration.** The LLM's self-reported confidence is not reliable. Few-shot rated 283 of 300 answers at 0.9 or above; those were right 91.9% of the time, and the 15 answers rated 0.7–0.9 were right only 66.7% of the time. The baseline's predicted probabilities track its accuracy much more closely (0.9–1.0: 98.8% correct; below 0.5: 58.3%). In practice, the LLM's confidence score should not be used to route low-confidence cases to humans without recalibration.

## Error analysis

All 29 few-shot errors were reviewed and labelled. Labels were drafted with an LLM and then reviewed and corrected by me.

| Error type | Count | Meaning |
| --- | --- | --- |
| model_wrong | 4 | The narrative is clear and the model picked the wrong product |
| label_wrong | 10 | The consumer chose the wrong product; the model's answer fits better |
| ambiguous | 15 | The complaint involves two products, or the true product is not one of the 6 |

Only about 4 of the 300 test complaints (1.3%) are clear model mistakes. Complaints the consumer filed as "Credit card" account for 12 of the 29 errors, and 11 of those 12 are label noise or ambiguous: debit cards, prepaid cards and fintech app accounts are often filed as credit cards. Two patterns explain most of the rest:

1. **Fintech apps blur the categories.** Complaints about Chime, Cash App, Square or MoneyLion sit between "Checking or savings account" and "Money transfer", and consumers file them under either.
2. **Excluded categories get forced into the 6.** Credit reporting disputes, prepaid gift cards and personal or payday loans have no matching category, so any answer is partly wrong.

## Conclusion

- **Few-shot is worth it if the gain matters:** +4.3 points of macro-F1 over the baseline, at about 2.8 s per complaint and roughly 5× the input tokens of zero-shot.
- **Zero-shot is not worth it here:** it has similar latency to few-shot without a clear gain over a model that runs in a millisecond.
- **The ceiling is the labels, not the model.** With most remaining errors being label noise or overlap, the next step is to redesign the categories (for example, a separate fintech-app category and the excluded products added back) before trying larger models.

## Limitations

- One model, one prompt, one run; results may change with other models or prompts
- 300 test complaints, so per-category F1 rests on 50 examples each
- Two months of data; complaint mix can shift over time
- Labels are consumer-chosen, so measured accuracy understates true accuracy
- Run on the Gemini free tier, so latency includes rate limiting and no dollar cost is reported; the free tier may use inputs to improve Google's products, which is acceptable only because this data is public

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/config.py` | Paths, categories, model names, settings |
| `src/prepare_data.py` | Cleans the CFPB export and builds the test, train and few-shot splits |
| `src/baseline.py` | TF-IDF + logistic regression baseline |
| `src/llm_classify.py` | Calls Gemini (or a local model with `--backend ollama`) with a response schema, rate limiting and a per-prompt cache, so interrupted runs resume |
| `src/evaluate.py` | Metrics, paired bootstrap, calibration, confusion matrices and the error sample |
| `results/` | `summary.md` (all result tables), a confusion matrix per method, and `error_review_labeled.csv` (the 29 reviewed errors) |
| `run_in_colab.ipynb` | Runs every step in order on Google Colab |
| `requirements.txt` | Python packages for running outside Colab |
| `tests/make_fake_data.py` | Fake data for offline testing with `--mock` |

## How to run

1. Download a CFPB export with narratives. Put this repository in Google Drive as `MyDrive/llm-complaint-classifier`, and the export (`CCDB_Export...`) at the top level of `MyDrive`.
2. Add a Gemini API key named `GEMINI_API_KEY` to Colab Secrets.
3. Open `run_in_colab.ipynb` and run the cells from top to bottom: prepare data, baseline, zero-shot, few-shot, evaluate.

Offline check without an API key (this overwrites `data/`, so use a copy of the project):

```bash
python tests/make_fake_data.py fake_export.zip
python src/prepare_data.py fake_export.zip
python src/baseline.py
python src/llm_classify.py --mode zero --mock
python src/evaluate.py
```
