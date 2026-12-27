# Social Media Monitoring

What are people saying about a brand, who and where are they, and what should the brand do about it?
This project answers those questions from tweets, using LSTM, GRU and RoBERTa models and a dashboard.

![Dashboard](results/figures/dashboard.png)

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + LogReg | 0.801 | 0.747 |
| BiLSTM | 0.804 | 0.760 |
| BiGRU | 0.801 | 0.758 |
| **RoBERTa** | 0.868 | 0.828 |

Test set of 2,143 tweets the models never saw. Neural models are averages over 3 random seeds.
Macro F1 counts the three classes equally; always answering "negative" would already give 63% accuracy.

## Run it

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Get the models** (one of these):

```bash
gh release download v1.0 --pattern models.zip && unzip models.zip   # trained models, about 440 MB
python train.py roberta reason-roberta                              # or train them yourself; a GPU helps
```

**Open the dashboard:**

```bash
streamlit run app.py
```

Without the models the dashboard still opens; only "Try a tweet" and "My own CSV" need them.
The dataset downloads itself on first use.

| Command | What it does |
|---|---|
| `python train.py` | Trains everything (add names, such as `lstm gru`, for some models only) |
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
| `monitor/baseline.py`, `rnn.py`, `transformer.py` | The models |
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

## Limits

English only, eight days, one industry. Complaint reasons are airline categories and do not fit other brands. No age, gender or interests. Locations come from user profiles and cover
30% of tweets. It reads saved tweets or a CSV, not a live feed.
