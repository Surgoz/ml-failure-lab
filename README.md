# ML failure lab

23 evaluation bugs that make ML scores lie. Each one runs in seconds on a CPU, shows the wrong result, the correction, and a test of the requirement.

[![Tests](https://github.com/sricharanreddycheruku/ml-failure-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/sricharanreddycheruku/ml-failure-lab/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/ml-failure-lab)](https://pypi.org/project/ml-failure-lab/)
[![Python versions](https://img.shields.io/pypi/pyversions/ml-failure-lab)](https://pypi.org/project/ml-failure-lab/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-site-informational)](https://sricharanreddycheruku.github.io/ml-failure-lab/)

![Terminal output of the group-leakage case: accuracy 1.0 with overlapping entities, 0.5 with held-out entities](docs/images/terminal.svg)

## Quick start

```text
pip install ml-failure-lab
ml-failure-lab list
ml-failure-lab run group-leakage
```

Open a case in Colab, with nothing to install:
[![Group leakage](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/group-leakage.ipynb) [![Minority recall](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/minority-recall.ipynb) [![Feature selection](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/feature-selection.ipynb) [![Check your split](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/check-your-split.ipynb) [![Future rolling feature](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sricharanreddycheruku/ml-failure-lab/blob/main/notebooks/future-rolling-feature.ipynb)

Read the [documentation site](https://sricharanreddycheruku.github.io/ml-failure-lab/). If this saved you from a misleading score, a star helps others find it.

## The 100% to 50% example

| Test split | Accuracy |
|---|---:|
| Test records include people seen in training | 100% |
| Test records come from people held out of training | 50% |

Both results come from the same small synthetic example. The second split measures performance on new people.

Start with a question: **does 100% test accuracy mean this model works for people it has never seen?** The first experiment gets 100% by recognizing repeated fictional people. Holding out whole people changes the question and the result.

Every case includes an incorrect approach, a correction, measured output, and a test for the declared requirement. The examples use synthetic data and run on a CPU. No dataset download, GPU, paid API, or account is needed to run them.

## Install from source

You need Python 3.11 or newer and Git. From a terminal:

```text
git clone https://github.com/sricharanreddycheruku/ml-failure-lab.git
cd ml-failure-lab
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

If PowerShell prevents activation, use `.venv\Scripts\python.exe` in place of `python` in the commands below. You do not need to change your system's execution policy.

Install and run:

```text
python -m pip install -e .
python -m ml_failure_lab list
python -m ml_failure_lab run group-leakage
```

An editable install makes the package use the files in this checkout. The first installation downloads NumPy and scikit-learn. After installation, the experiments themselves run offline.

For the 99% accuracy example, run:

```text
python -m ml_failure_lab run minority-recall
```

The test set has 495 majority-class records and five minority-class records. Predicting the majority class for everyone gets 495 of 500 predictions right, but detects none of the five minority examples. Minority recall is the fraction of actual minority examples detected, so it is 0% here. The correction adds this information to the report; it does not improve the classifier.

## Verify a case in CI

Use `verify --json` to read the case, approach, `PASS`/`FAIL` status and reason
without parsing terminal text:

```text
python -m ml_failure_lab verify training-as-test --approach fixed --json
```

```json
{
  "case": "training-as-test",
  "approach": "fixed",
  "status": "PASS",
  "reason": "training-as-test meets its declared requirement."
}
```

Verification still exits with code 0 for a pass and 1 for a failed requirement.
For example, `--approach bad --json` reports `FAIL` and the overlap reason with
exit code 1. Omitting `--json` keeps the existing text output.

## Check your own train/test files

Use `check-split` to inspect shared source IDs and exact feature rows in two CSV files. Add `--require-new-ids` when your evaluation requires new sources, and `--time-column` when every training record should be earlier than every test record: the report then shows the latest training time and the earliest test time, and says whether they overlap. Add `--label-column` to report per-class counts in each split and identify classes missing from either side. The label report includes class names; without this option, the existing report is unchanged. The command runs locally and does not print IDs or feature-row values.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --features measurement_a measurement_b --label-column target --require-new-ids --json
```

See the [CSV walkthrough](docs/checking-your-split.md) for supplied examples, exit codes and limits. Identical feature values are a reason to investigate, not proof of leakage. Disjoint IDs check one requirement, not the quality of your entire evaluation.

## Available cases

| Case | Question | What the correction does |
|---|---|---|
| [group-leakage](docs/cases/group-leakage.md) | Are test entities really absent from training? | Places all records of an entity on one side of the split |
| [training-as-test](docs/cases/training-as-test.md) | Did a generalization score use only unseen records? | Scores a holdout with record IDs disjoint from fit |
| [feature-selection](docs/cases/feature-selection.md) | Did choosing features use held-out labels? | Fits the feature selector on training rows only |
| [validation-target-encoding](docs/cases/validation-target-encoding.md) | Can validation labels change the values given to the model? | Learns category means from training labels only |
| [tuning-on-test](docs/cases/tuning-on-test.md) | Did the final test records choose the hyperparameter they then report? | Chooses the hyperparameter on validation records, then scores test once |
| [minority-recall](docs/cases/minority-recall.md) | Does the model detect the rare target class? | Reports minority recall and support alongside accuracy |
| [subgroup-reporting](docs/cases/subgroup-reporting.md) | Does the aggregate describe each predefined group? | Shows performance for every predefined group |
| [source-image-split](docs/cases/source-image-split.md) | Do augmented versions of the same source image leak across the train/test split? | Keeps all versions of each source image in the same split. |
| [duplicate-records-split](docs/cases/duplicate-records-split.md) | Do exact duplicates, spelled differently, appear on both sides of the split? | Groups the canonical records before splitting, so every copy lands on one side |
| [different-comparison-records](docs/cases/different-comparison-records.md) | Were candidates evaluated on the same held-out records? | Aligns predictions and targets by record ID, then compares the same test set |
| [resampled-test-population](docs/cases/resampled-test-population.md) | Was the report measured on the original test population? | Retains the declared test IDs and class prevalence |
| [unequal-batch-metrics](docs/cases/unequal-batch-metrics.md) | Does the batch mean measure accuracy over all records? | Counts correct predictions across all records |
| [numeric-feature-order](docs/cases/numeric-feature-order.md) | Does passing a NumPy array preserve the meaning of numeric columns? | Aligns named columns to the training schema order before prediction |
| [future-rolling-feature](docs/cases/future-rolling-feature.md) | Was every observation in a rolling feature available at prediction time? | Averages only observations from earlier timestamps |
| [post-outcome-feature](docs/cases/post-outcome-feature.md) | Was every input available when the prediction was made? | Filters features by their availability at each prediction |
| [test-scaler-refit](docs/cases/test-scaler-refit.md) | Did test preprocessing preserve the training scale and origin? | Transforms test inputs using the training-fitted scaler parameters |
| [training-only-imputation](docs/cases/training-only-imputation.md) | Did missing-value imputation fit statistics on training rows only? | Fits the imputer on training rows only and transforms test rows |
| [fold-local-scaling](docs/cases/fold-local-scaling.md) | Did each scaler exclude the fold’s validation IDs? | Fits a new scaler using each fold's training IDs |
| [future-period-split](docs/cases/future-period-split.md) | Does the evaluation describe a model frozen before a future period? | Fits only labels known by the freeze time and evaluates later predictions |
| [positive-class-column](docs/cases/positive-class-column.md) | Do predicted event probabilities correspond to the declared positive class? | Selects the probability column matching the declared positive class |
| [mse-broadcasting](docs/cases/mse-broadcasting.md) | Does MSE compare each target with its own prediction? | Rejects target and prediction arrays whose shapes differ |
| [test-tuned-threshold](docs/cases/test-tuned-threshold.md) | Was the threshold chosen without the final test labels? | Tunes on validation, freezes it, then evaluates the test |
| [restored-units](docs/cases/restored-units.md) | Is the reported error in the units the target was declared in? | Restores the transform first, then reports m^2 and m |

Run another case or print structured results:

```text
python -m ml_failure_lab run feature-selection
python -m ml_failure_lab run minority-recall --json
python -m ml_failure_lab run different-comparison-records --json
```

## See the requirement fail, then pass

```text
python -m ml_failure_lab verify group-leakage --approach bad
python -m ml_failure_lab verify group-leakage --approach fixed
```

The first command prints `FAIL` and exits with status 1. The second prints `PASS` and exits with status 0. The failure is intentional: it exposes the incorrect approach.

A test here is a check of a stated condition, such as whether train and test contain any of the same people. A higher score does not establish that the condition was met. Some corrections reduce an inflated score. The minority-recall correction changes the report while keeping the same classifier.

## Contribute a useful case

If you have encountered a misleading metric, a data split that answered the wrong question, or preprocessing that leaked held-out information, help turn it into a small runnable case.

For your first contribution:

1. Use the [contribution map](docs/contribution-map.md) to find a task by topic and starting knowledge, or browse [starter issues](https://github.com/sricharanreddycheruku/ml-failure-lab/labels/good%20first%20issue). Read the comments. If someone has already agreed to work on it, choose another issue.
2. Comment with a short outline of your approach before coding. Describe the input, the misleading step, and the requirement you will check. We can work through questions in the issue.
3. Once the approach is agreed, follow [CONTRIBUTING.md](CONTRIBUTING.md) and the [case template](templates/case/README.md) to add the experiment, explanation and tests in one pull request.

You can also propose a case before writing code. If you are still learning, try an existing case and point out a specific step that is confusing. That feedback helps us improve the explanation.

A complete contribution includes the experiment, explanation, correction, and verification. Useful improvements to the runner, tests, setup instructions and accessible documentation are welcome too. Name-only entries, duplicate cases and untested advice do not help the project.

## Development checks

```text
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m build
```

The workflow runs tests on Windows and Linux with Python 3.11 through 3.14. Check the [Actions results](https://github.com/sricharanreddycheruku/ml-failure-lab/actions) for the actual status of each run.

If you use [uv](https://docs.astral.sh/uv/), `uv.lock` also records a resolved dependency set:

```text
uv sync --locked --extra dev
uv run python -m pytest -q
```

The pip workflow above resolves versions within the package's supported dependency ranges. Use the lock when you want the recorded resolution.

## Contributors

Thank you to everyone who has added cases, fixed bugs or improved the docs. If the lab helped you, a star helps other people find it.

[![Contributors](https://contrib.rocks/image?repo=sricharanreddycheruku/ml-failure-lab)](https://github.com/sricharanreddycheruku/ml-failure-lab/graphs/contributors)

## Scope and references

This is an educational collection. Its small fixtures expose particular mechanisms; their exact scores are not forecasts for real datasets. A passing case check verifies that case's requirement and does not certify an arbitrary ML project.

The topic already has useful resources. See [scikit-learn's common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [Equinor's ML pitfalls course](https://github.com/equinor/ml-pitfalls), and [Kapoor and Narayanan's research on leakage](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/). Our experiments use original synthetic fixtures. Cases should cite relevant sources and explain their own limits.

See the [roadmap](docs/roadmap.md), [code of conduct](CODE_OF_CONDUCT.md), and [MIT license](LICENSE).
