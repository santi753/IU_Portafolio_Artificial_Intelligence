# newsentiment: installation and user guide

newsentiment is a command-line tool that fetches recent Google News headlines for a company and
classifies each one as negative, neutral or positive. This guide covers installation on Windows,
usage and the Jupyter notebooks. The steps and times were tested on 18 December 2026 in a fresh
copy on Windows 11 with Python 3.12.3; not tested were the ZIP download, the Kaggle download and
macOS/Linux.

## 1. Requirements

| Item | Details |
|---|---|
| Operating system | Windows 10 or 11 (tested on Windows 11). macOS and Linux have not been tested. |
| Python | Python 3.12 from the python.org installer, with "py launcher" selected (the default). The pinned package versions were tested with 3.12 only. |
| Git | Optional. Without Git, use "Download ZIP" on GitHub or the submitted zip folder. |
| Internet access | Needed to install the packages and, at run time, to fetch headlines from Google News. |
| Disk space | About 600 MB. The virtual environment took 587 MB and the project itself less than 10 MB. |
| Time | About 3 minutes to install (2 min 42 s for the packages in the test run). |

## 2. Get the code

Open Windows PowerShell and choose **one** of the following options.

- **With Git:**

  ```powershell
  git clone https://github.com/santi753/IU_Portafolio_Artificial_Intelligence.git
  cd IU_Portafolio_Artificial_Intelligence
  ```

- **Without Git:** on https://github.com/santi753/IU_Portafolio_Artificial_Intelligence, click
  "Code" and then "Download ZIP", or use the submitted zip folder. Unzip it and change into the
  folder that contains `README.md` and `requirements.txt`. Put the path in quotes if it contains
  spaces:

  ```powershell
  cd "C:\path to\IU_Portafolio_Artificial_Intelligence-main"
  ```

Run all of the following commands in this project folder.

## 3. Create and activate a virtual environment

A virtual environment keeps the project's packages in the subfolder `.venv`, separate from the rest
of the computer. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

After activation, the prompt starts with `(.venv)`. The command `python --version` should now
print `Python 3.12.x`.

If activation fails with "Activate.ps1 cannot be loaded because running scripts is disabled on this
system", allow scripts for the current PowerShell window only and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If PowerShell asks for confirmation, answer `Y`. The setting ends when the window is closed.

Other shells:

- Command Prompt (cmd.exe): `.venv\Scripts\activate.bat`
- macOS/Linux (not tested): `python3.12 -m venv .venv`, then `source .venv/bin/activate`

In each new terminal window, activate the environment again. The command `deactivate` leaves it.

## 4. Install the packages

With the environment activated:

```powershell
python -m pip install -r requirements.txt
```

This installs the tested versions of all packages, including Jupyter and pytest, and the project
package itself (editable mode). The install succeeded if one of the last lines starts with
`Successfully installed`.

pip may end with "[notice] A new release of pip is available". PowerShell can show this notice in
red as `NativeCommandError`. The notice is harmless, and you do not need to update pip.

Check the install by showing the help text:

```powershell
python -m newsentiment --help
```

The first line of the output is `usage: python -m newsentiment [-h] [--days DAYS] [--top TOP] [--no-save]`.

## 5. Check the installation

The unit tests run offline in about 10 seconds:

```powershell
pytest
```

Expected summary without the training data: **`108 passed, 3 skipped`**. The 3 skipped tests need
the training data from section 7. Once that data is in place, the summary is `111 passed`.

## 6. Use the tool

```powershell
python -m newsentiment <company> [--days N] [--top N] [--no-save]
```

| Argument | Meaning | Default |
|---|---|---|
| `company` | Company name used as the search query. Put names with spaces in quotes. | required |
| `--days N` | Look-back window in days (at least 1) | 7 |
| `--top N` | Number of newest headlines listed in the report (0 or more) | 10 |
| `--no-save` | Do not write the raw news cache and the result CSV files | files are written |
| `-h`, `--help` | Show the help text | |

Examples:

```powershell
python -m newsentiment Tesla
python -m newsentiment "Deutsche Bank" --days 3 --top 3 --no-save
```

Below is an excerpt from the Tesla run of the verification, with paths shortened. Headlines change
every day, so your output will be different.

```text
100 fetched -> 99 kept: 0 press releases, 0 quote pages, 0 off-topic, 1 duplicates

Sentiment report: Tesla
============================================================
Headlines: 99   Period: 2026-12-11 to 2026-12-18

  negative    6.1%  (6)
  neutral    79.8%  (79)
  positive   14.1%  (14)

Net sentiment: +8.1  (scale -100 to +100)
Low-confidence headlines (confidence < 0.5): 19   Mean confidence: 0.620

Latest 10 headlines (* = low confidence):
  2026-12-18  neutral  0.800  Tesla Was Supposed To Be Losing Europe. The Data Says Otherwise
  2026-12-18  neutral  0.521  Round Rock police investigating crash involving Tesla Cybercab
  2026-12-17  neutral  0.479* Tesla Stock Is Down 18% in 2026. Europe Could Help in 2027.
  ...

Saved files:
  C:\...\data\news\tesla_20261218-1232.csv
  C:\...\outputs\results\tesla_20261218-1232_headlines.csv
  C:\...\outputs\results\tesla_20261218-1232_summary.csv
```

What the output means:

- **First line:** items returned by the feed and items kept after cleaning. Cleaning removes the
  company's own press releases (publisher name equal to the company name), stock quote pages,
  off-topic items (company name not in the title as a whole word) and duplicates.
- **Class shares:** share of the kept headlines per predicted class, with counts in brackets.
- **Net sentiment:** (positive − negative) / n × 100, rounded to one decimal, on a scale from −100
  (all negative) to +100 (all positive). Here: (14 − 6) / 99 × 100 = +8.1.
- **Mean confidence:** average confidence over all kept headlines. A headline's confidence is the
  model's highest class probability.
- **Low confidence:** headlines with a confidence below 0.5 are counted and marked with `*`. In
  notebook 02, such predictions were only about 52 % correct.
- **Headline lines:** publication date (UTC), predicted class, confidence and title (cut after 90
  characters).

Files written without `--no-save` (relative to the project folder):

| File | Content |
|---|---|
| `data/news/<company>_<YYYYMMDD-HHMM>.csv` | The raw feed as received: company, title, source, published, link, fetched_at |
| `outputs/results/<company>_<YYYYMMDD-HHMM>_headlines.csv` | One row per kept headline: company, published, source, title, sentiment, confidence, low_confidence, link |
| `outputs/results/<company>_<YYYYMMDD-HHMM>_summary.csv` | One row: company, created_utc, n, count and share per class, net_sentiment, mean_confidence, n_low_confidence |

`<company>` is the name in lower case, with every run of other characters replaced by `-`
("Deutsche Bank" becomes `deutsche-bank`). The time stamp is in UTC. The two result files are only
written if at least one headline is kept. With `--no-save`, nothing is written and only the report
is printed.

| Exit code | Meaning |
|---|---|
| 0 | Success, including "No recent headlines found for ..." |
| 1 | The news could not be fetched (message starting `Error: Could not fetch news for ...`) |
| 2 | Invalid arguments, for example `--days 0` or an empty company name |

A run took 4–7 seconds in the test. The request gives up after 15 seconds.

**Main limitation:** the model was trained on sentences from financial news articles, not on
headlines, and it under-detects negative headlines (none of the 6 negative headlines in the
hand-labelled validation set was recognised). As a result, negative shares are too low and net
sentiment is biased upwards.

## 7. Optional: training data

The training data is only needed to re-run the notebooks and the 3 skipped tests. The trained model
is included in the repository.

1. Download "Sentiment Analysis for Financial News" from
   https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news. This needs a
   free Kaggle account.
2. Unzip the download. Copy `all-data.csv` and the four files `Sentences_50Agree.txt`,
   `Sentences_66Agree.txt`, `Sentences_75Agree.txt` and `Sentences_AllAgree.txt` (from the folder
   `FinancialPhraseBank-v1.0`) into `data/raw/`.
3. Run `pytest` again. Expected: `111 passed`.

The data is the Financial PhraseBank (Malo et al., 2014), licensed under CC BY-NC-SA 3.0. It is
not redistributed in this repository.

## 8. Notebooks

Start Jupyter from the activated environment, in the project folder:

```powershell
jupyter notebook
```

Jupyter opens in the browser. Keep the terminal open, and stop Jupyter there with Ctrl+C when you
are done. Open a notebook in the `notebooks` folder. The kernel should be **"Python 3 (ipykernel)"**,
the kernel of the virtual environment; if it is not, choose it with Kernel > Change Kernel…. Run
each notebook with Kernel > Restart Kernel and Run All Cells…, in this order:

| Notebook | Needs | Writes | Run time |
|---|---|---|---|
| `01_eda.ipynb` | `data/raw/all-data.csv` | `outputs/metrics/eda_summary.json`, `outputs/figures/fig_class_distribution.png` | about 20 s |
| `02_training_evaluation.ipynb` | `all-data.csv`, the four `Sentences_*Agree.txt` files, `data/split.json` (included) | the model in `models/`; every file in `outputs/metrics/` except `eda_summary.json` and the two `real_news_*` files; three figures in `outputs/figures/`; `outputs/analysis/v2_oof_errors.csv` | about 2 min 10 s |
| `03_validation_demo.ipynb` | the model, the training data, `data/validation/` (included), one saved feed each for Tesla, Airbus and Siemens in `data/news/` | `outputs/metrics/real_news_predictions.csv`, `outputs/metrics/real_news_results.json`, three figures in `outputs/figures/` | about 35 s |

The run times were measured with `jupyter nbconvert` (see below) and include starting the kernel.

**Warning:** running 02 retrains the model and overwrites the delivered model files in `models/` and
the metrics and figures listed above. In the verification run, all metrics were reproduced exactly
(test macro-F1 0.740); only the training date and Python version in `model_metadata.json` changed.
To keep the delivered files, work on a copy of the folder. With Git, `git restore models outputs`
brings them back.

**Notebook 03 and saved feeds:** for each of Tesla, Airbus and Siemens, notebook 03 reads the newest
saved feed in `data/news/` (the alphabetically last file `<company>_*.csv`). The feeds of
14 November 2026 used in the presentation are third-party content and not in the repository. On a
fresh copy, save new feeds first (without `--no-save`):

```powershell
python -m newsentiment Tesla
python -m newsentiment Airbus
python -m newsentiment Siemens
```

The validation part (sections 1–7) uses the 30 frozen headlines in `data/validation/`, whose
SHA-256 hash is checked first. It reproduces the reported results exactly: accuracy 0.467,
macro-F1 0.348. The demo part (section 8) shows the new feeds. Its reports, the `demo` entries in
`real_news_results.json` and `fig_company_shares.png` therefore differ from the presentation, while
the written observations at the end still describe the 14 November feeds.

Optionally, run a notebook without the browser. The executed copy goes to another folder, and the
delivered notebook stays unchanged:

```powershell
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir "$env:TEMP\nb_run" notebooks\01_eda.ipynb
```

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "Activate.ps1 cannot be loaded because running scripts is disabled on this system" | PowerShell execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again; or use cmd.exe (section 3) |
| "The term 'py' is not recognized", `py -3.12` answers "No suitable Python runtime found", or `python --version` is not 3.12 | Python 3.12 or the py launcher is missing, or the environment is inactive or was created with another version | Install Python 3.12 from python.org with "py launcher" selected (`py -0` lists installed versions). Delete `.venv` and repeat section 3. |
| "No module named newsentiment" | The environment is not active, or section 4 was skipped | Activate the environment and install the packages |
| Red `NativeCommandError` with "[notice] A new release of pip is available" | pip writes the notice to the error stream | Harmless; check for `Successfully installed` |
| `BrokenProcessPool` in notebook 02 | A worker process of the parallel grid search was lost (Windows) | Re-run the notebook |
| Tracebacks with `KeyError: ...joblib_memmapping_folder...` in the terminal during notebook 02 | Clean-up messages from joblib worker processes | Harmless; the notebook still completes |
| Warnings about the "Proactor event loop" or a kernel "running over TCP without encryption" | Messages from the Jupyter libraries on Windows | Harmless |
| `FileNotFoundError: Training data not found at ...\data\raw\all-data.csv` | Training data missing | Section 7 |
| "No recent headlines found for ..." | See the first output line. `N fetched -> 0 kept`: no title contains the company name as a whole word. `0 fetched`: no results, or Google answered with a page that is not RSS (e.g. a consent or Wi-Fi login page), which the tool reads as an empty feed | Try another spelling or a longer `--days`. Log in to a Wi-Fi page with a browser. The tool cannot accept a consent page (known limitation): retry later or from another network |
| A name such as "Yahoo!" always gives no headlines | Known limitation: the whole-word check fails when the name starts or ends with punctuation, so every title is removed as off-topic | Leave out the punctuation (`Yahoo`) |
| `Error: Could not fetch news for ...` (exit code 1) | No connection, a proxy or firewall, a timeout after 15 s, or an HTTP error from Google | Check the connection; wait and retry |
| Notebook 03: `FileNotFoundError: No news cache for 'Tesla' in ...` | No saved feed for that company | Run `python -m newsentiment Tesla` (and Airbus, Siemens) without `--no-save` |
| "ModuleNotFoundError" inside a notebook | Jupyter was started outside the environment, or another kernel is selected | Start `jupyter notebook` from the activated environment; select "Python 3 (ipykernel)" |

## 10. Uninstall

Close Jupyter and the terminal, then delete the project folder. The virtual environment is inside
it, and nothing else was installed; Python itself stays. To also clear pip's download cache, run
`python -m pip cache purge` before deleting the folder.
