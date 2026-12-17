# Freight rate prediction

Predicts the posted rate of 12,000 loads in November and December 2025 from ten months of earlier loads (January to October).

**Result:** 1.4% average error (about $32 per load) when trained on the past and tested on the next two months, with almost no bias.

## Run it

Put the four assessment CSV files in `data/`, named as in the assessment README (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`). They are not republished here.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/validate.py   # backtests, checks and report figures (about 1 minute)
python src/predict.py    # writes validation_predictions.csv and december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## Where things are

| File | What it does |
|---|---|
| `src/data.py` | Loads the files, repairs weights, averages the market index by day and flags impossible rates |
| `src/features.py` | Features that still work in future months and unseen cities |
| `src/model.py` | The two-stage model |
| `src/validate.py` | Time-based backtests, unseen-city test and the `quote_signal` check |
| `src/predict.py` | Trains on all labelled months and writes the predictions |
| `reports/report.pdf` | The written report |

## Main ideas

1. **Split by time, not at random.** The loads to predict come after every training load.
2. **`quote_signal` is left out.** It tracks the rate almost perfectly inside a month, but its direction flips between months and it carries no information in November and December.
3. **Two stages.** A linear model carries everything that changes over time, because it can extrapolate. A small tree model then corrects local patterns using only features that do not change over time.
