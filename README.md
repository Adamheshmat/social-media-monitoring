# Social Media Monitoring

What are people saying about a brand, who and where are they, and what should the brand do about it?
This project answers those questions from tweets and Skytrax reviews, using LSTM, GRU and RoBERTa models and a dashboard.

![Dashboard](results/figures/dashboard.png)

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + LogReg | 0.801 | 0.747 |
| BiLSTM | 0.830 | 0.778 |
| BiGRU | 0.824 | 0.774 |
| **RoBERTa** | 0.872 | 0.832 |

Test set of 2,143 tweets the models never saw. Neural models are averages over 3 random seeds.
Macro F1 counts the three classes equally; always answering "negative" would already give 63% accuracy.

**On another platform.** The tweet model never saw a review, yet its mood matches the reviewer's own "would recommend"
answer in 88% of 2,713 Skytrax reviews. Its mistakes are mostly happy reviewers it calls unhappy.

**How the settings were chosen.** `experiments.py` compares every setup on validation data only; the scores are in
`results/experiments.csv`. Tuning clearly helped the LSTM and GRU on the test set. RoBERTa's gain there (0.828 to
0.832) is too small to be certain, and so is the complaint-reason model's (0.607 to 0.613).

**Tried and dropped.** Predicting who a reviewer travels with reached only 0.477 macro F1. We had
set 0.60 as the minimum, so the dashboard shows only what reviewers stated themselves.

## Run it

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Get the models** (one of these):

```bash
gh release download v1.2 --pattern models.zip && unzip models.zip   # trained models, about 440 MB
python train.py roberta reason-roberta                              # or train them yourself; a GPU helps
```

**Open the dashboard:**

```bash
streamlit run app.py
```

Without the models the dashboard still opens; only "Test a tweet" and "My CSV" need them.
Both datasets download themselves on first use.

| Command | What it does |
|---|---|
| `python train.py` | Trains everything (add names, such as `lstm gru`, for some models only) |
| `python experiments.py roberta` | Reruns the trials for one model; finished trials are skipped |
| `python evaluate.py` | Scores the saved predictions, writes `results/metrics.json` and the figures |
| `python -m pytest` | Runs the tests |
| `jupyter nbconvert --to notebook --execute --inplace walkthrough.ipynb` | Reruns the walkthrough |

## What is where

| Path | Contents |
|---|---|
| `walkthrough.ipynb` | The whole project explained step by step. **Start here.** |
| `docs/` | Report (Word) and slides (PowerPoint, with speaker notes) |
| `app.py` | Dashboard |
| `monitor/data.py` | Download, repair, clean, split |
| `monitor/reviews.py` | The Skytrax reviews |
| `monitor/baseline.py`, `rnn.py`, `transformer.py` | The models |
| `experiments.py` | Every setup we tried |
| `monitor/insights.py` | Alerts, audience, places, advertising suggestions |
| `monitor/predict.py` | Labels new tweets and explains the answer |
| `results/` | Test predictions, metrics and figures |

## Data

[Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment):
14,640 labelled tweets about six US airlines, February 2015, licensed CC BY-NC-SA 4.0 (non-commercial).
We fix three faults in the published file:

- "Delta" tweets are really addressed to @JetBlue, so they are renamed.
- In 1,525 tweets the words *cancel*, *late* and *booking* had been overwritten with label names
  ("later" became "Late Flightr"). They are restored.
- Repeated tweets are removed before splitting.

**[Skytrax User Reviews](https://github.com/quankiquanki/skytrax-reviews-dataset):** 2,713 reviews of the same six
airlines, up to August 2015. They add a second platform, home country, cabin class and traveller type. The two sources
are never mixed. Skytrax's own terms for reuse are unclear, so the reviews are downloaded and not stored here.

## Limits

English only, eight days, one industry. Complaint reasons are airline categories and do not fit other brands.
No age, gender or interests. Locations come from user profiles: a city for 30% of tweets, a broad region for 68%. It reads saved tweets or a CSV, not a live feed.
