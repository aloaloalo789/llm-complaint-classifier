# Results (gemini-3.5-flash-lite)

Test set: 300 complaints, 6 categories.

## Overall

| Method | Accuracy | Macro-F1 | Invalid outputs | Mean latency (s) | p95 latency (s) | Avg tokens in / out |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.860 | 0.860 | 0 | 0.001 | 0.001 | n/a |
| llm_zero | 0.873 | 0.874 | 0 | 3.282 | 9.940 | 350 / 48 |
| llm_few | 0.903 | 0.903 | 0 | 2.807 | 7.482 | 1668 / 47 |

## Macro-F1 differences (1000 paired bootstrap resamples)

| Comparison | Difference | 95% interval | Clear difference? |
| --- | --- | --- | --- |
| llm_zero vs baseline | +0.014 | [-0.022, +0.049] | no (interval includes 0) |
| llm_few vs baseline | +0.043 | [+0.006, +0.081] | yes |
| llm_few vs llm_zero | +0.029 | [+0.007, +0.051] | yes |

## F1 by category

| Category | baseline | llm_zero | llm_few |
| --- | --- | --- | --- |
| Debt collection | 0.902 | 0.922 | 0.931 |
| Checking or savings account | 0.752 | 0.779 | 0.838 |
| Credit card | 0.812 | 0.826 | 0.826 |
| Money transfer, virtual currency, or money service | 0.835 | 0.809 | 0.893 |
| Mortgage | 0.909 | 0.950 | 0.959 |
| Vehicle loan or lease | 0.949 | 0.959 | 0.970 |

## Calibration: baseline

| Stated confidence | Count | Actual accuracy |
| --- | --- | --- |
| 0.0–0.5 | 60 | 0.583 |
| 0.5–0.7 | 66 | 0.833 |
| 0.7–0.9 | 94 | 0.947 |
| 0.9–1.0 | 80 | 0.988 |

## Calibration: llm_zero

| Stated confidence | Count | Actual accuracy |
| --- | --- | --- |
| 0.0–0.5 | 0 | - |
| 0.5–0.7 | 2 | 0.500 |
| 0.7–0.9 | 17 | 0.529 |
| 0.9–1.0 | 281 | 0.897 |

## Calibration: llm_few

| Stated confidence | Count | Actual accuracy |
| --- | --- | --- |
| 0.0–0.5 | 1 | 0.000 |
| 0.5–0.7 | 1 | 1.000 |
| 0.7–0.9 | 15 | 0.667 |
| 0.9–1.0 | 283 | 0.919 |

## Error review

29 random mistakes from llm_few saved to error_review.csv. Label each as model_wrong, label_wrong or ambiguous.
