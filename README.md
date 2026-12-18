# IU_Portafolio_Artificial_Intelligence

**Status:** Final version — Phase 3 (December 2026)

A Python command-line tool that fetches recent Google News headlines for a company and classifies
each one as negative, neutral or positive. The classifier is a TF-IDF + logistic regression model
trained on the Financial PhraseBank; training and evaluation are documented in Jupyter notebooks.

## Quick start

Windows PowerShell, Python 3.12, in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m newsentiment Tesla
```

[INSTALL.md](INSTALL.md) has the details: requirements, all options, output files, notebooks and
troubleshooting.

## Structure

```
src/newsentiment/    Python package
  news_fetcher.py    component 1: download Google News RSS headlines (no API key)
  preprocessing.py   component 2: strip publisher suffix, drop press releases, quote pages,
                     off-topic items and duplicates
  classifier.py      component 3: sentiment label + confidence per headline (saved model)
  reporter.py        component 4: summary statistics, console report, CSV export
  app.py             command-line application chaining the four components
  config.py, data.py, model.py, evaluation.py, validation.py, plotting.py   supporting modules
notebooks/           01 EDA, 02 training & evaluation, 03 real-news validation & demo
tests/               pytest unit tests (offline)
data/raw/            training data (not in the repository, see INSTALL.md section 7)
data/news/           news feeds saved by the CLI (git-ignored)
data/validation/     30 hand-labelled real headlines, frozen with a SHA-256 hash
data/split.json      the locked train/test split (row positions)
models/              final pipeline (sentiment_model.joblib) and its metadata
outputs/             metrics/ and figures/ from the notebooks; results/ from the CLI (git-ignored)
phase1_feasibility/  Phase 1 feasibility checks (dataset and news feed)
INSTALL.md           installation and user guide
```

## Documentation

- [INSTALL.md](INSTALL.md): installation, usage, output files, notebooks, troubleshooting
- Annotated notebooks in [notebooks/](notebooks/): every step explains what is done and why, and
  each notebook ends with its observations
- Docstrings in every module of [src/newsentiment/](src/newsentiment/)
- Unit tests in [tests/](tests/): 111 tests, offline; 3 of them are skipped without the training data
- Labelling rules of the validation set: [data/validation/LABELLING_GUIDE.md](data/validation/LABELLING_GUIDE.md)

## Results

| Evaluation | n | Result |
|---|---|---|
| 5-fold cross-validation on the training part (final model v3) | 3,868 | macro-F1 0.731 |
| Locked test set | 968 | accuracy 0.783, macro-F1 0.740 [0.706–0.772] |
| Test sentences where all annotators agreed | 448 | macro-F1 0.876 |
| Current Google News headlines, labelled blind | 30 | accuracy 0.467, macro-F1 0.348 [0.217–0.476] |
| "Always neutral" on the same 30 headlines | 30 | macro-F1 0.179 |

Brackets: 95 % bootstrap confidence interval (1,000 resamples). Sources:
`outputs/metrics/test_results.json` and `outputs/metrics/real_news_results.json`.

## Limitations

- **Domain gap:** the model learned from full sentences of financial news texts, while headlines are
  short and phrased differently. Negative headlines are under-detected (none of the 6 negative
  validation headlines is recognised), so negative shares are too low and net sentiment is biased
  upwards.
- **Small validation set:** 30 headlines from one week about three companies; one headline moves the
  accuracy by 3.3 points, so the intervals are wide.
- **Feed limits:** Google News returns at most 100 items per search. The search matches the name as
  a whole word, so "Siemens" also matches Siemens Energy and Siemens Healthineers.
- **Known edge cases:** a company name that starts or ends with punctuation (e.g. "Yahoo!") gives no
  headlines; an HTTP 200 answer that is not RSS (e.g. a consent page) is read as an empty feed
  ("No recent headlines found"); press offices with a longer name than the company (e.g. "Siemens
  Newsroom") are not removed as press releases.

## Data and licence

The training data is the Financial PhraseBank (Malo et al., 2014), obtained from Kaggle (Sinha,
2020) and licensed under CC BY-NC-SA 3.0. It is not redistributed in this repository; INSTALL.md
section 7 explains where to put it. Fetched headlines and the CLI results are third-party content:
`data/news/` and `outputs/results/` are git-ignored and stay local. The only exception is the set of
30 hand-labelled validation headlines used for the evaluation.

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt:
Detecting semantic orientations in economic texts. *Journal of the Association for Information
Science and Technology, 65*(4), 782–796. https://doi.org/10.1002/asi.23062

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M.,
Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M.,
Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Sinha, A. (2020). *Sentiment analysis for financial news* [Data set]. Kaggle.
https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news

## Tools

Python 3.12, pandas, scikit-learn, requests, feedparser, joblib, matplotlib, Jupyter, pytest, Git,
and Claude Code (AI coding assistant).

## Author

Pedro Santiago Mari Bitar, IU International University of Applied Sciences, DLBDSEAIS02.
