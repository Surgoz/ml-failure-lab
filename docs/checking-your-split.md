# Check your own CSV split

The experiments teach a mechanism with small synthetic inputs. This command applies two specific checks to your own CSV files, locally. It does not upload data.

An ID identifies the source you want to hold out, such as a person, device or original image. Multiple records can share that ID. Choose a source ID rather than a newly assigned row number if the question is performance on new sources.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --features measurement_a measurement_b --require-new-ids --json
```

The report counts shared IDs and affected test records, and lists up to five sorted shared IDs in `shared_id_examples` (printed as `Example shared IDs:` in text output when any IDs overlap). With `--features`, it also reports distinct shared feature rows, affected test rows, matching train/test pairs and up to five sorted distinct rows in `exact_feature_overlap.examples`. Each example contains the selected CSV values in the order passed to `--features`. The JSON array is empty when no rows match, and text output omits the examples line. The tool does not upload data, but these values appear in local output; check them before sharing a report or log.

Add `--normalize-features` to compare feature rows after trimming outer whitespace, collapsing runs of inner whitespace to one space, and ignoring case, so `Alice Smith ,NYC` matches `alice  smith,nyc`. The examples then show normalized values. IDs and labels are still compared exactly. Equivalent finite numeric values also match (for example, `1` and `1.0`, or `0.50` and `0.5`). Finite values are compared without converting to binary floats. Normalized examples use fixed-point notation unless the adjusted exponent is outside -1000 to 1000 or the canonical exponent is below -1000; those values use scientific notation to avoid excessive zero padding. Nonfinite values such as `nan` and `inf` remain text. It does not catch typos, reordered words, or approximate numeric matches such as `0.5` versus `0.50001`.

Add `--label-column` when you want to inspect class coverage as well. The report includes the count of each class in the training and test files, plus `missing_in_test` and `missing_in_train` lists. For example, a rare class present in training but absent from test is reported in `missing_in_test`. By default this is an informational check: it does not change the command's status or exit code. Add `--require-all-classes` (which needs `--label-column`) to make it a requirement: if any class is missing from either split, the status is `FAIL` and the command exits 1, and the report's `requirement` includes `all classes in both splits`. Using the flag without `--label-column` is invalid input and exits 2. Class names are included only when you explicitly request this option; without `--label-column`, `label_distribution` is `null` in JSON output and omitted from text output.

```text
python -m ml_failure_lab check-split train.csv test.csv --id-column source_id --label-column target --json
```

## Try the supplied files

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-new-sources.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
```

The first command exits 1. It finds one shared source ID affecting one test record (printing `Example shared IDs: person-01`, or `"shared_id_examples": ["person-01"]` with `--json`), and one shared feature row:

```text
Example shared feature rows: [["12", "3"]]
```

The second exits 0 because the declared source IDs are disjoint (with `"shared_id_examples": []` in JSON and no `Example shared IDs:` line in text output). These are original synthetic CSV files, not measurements from a deployed model.

## Choose the evaluation question

Shared IDs can be appropriate when predicting new observations of known people or devices. With `--require-new-ids`, a shared ID violates the new-source requirement and exits 1. Invalid files exit 2, including empty data, missing columns, blank checked values or malformed records.

Add `--require-new-features` when you expect the selected feature rows to be disjoint across the files. A feature row in both files fails the `new feature rows` requirement even if its IDs differ. The flag needs `--features` and exits 2 without it. It uses normalized values when `--normalize-features` is also set. Combine it with `--require-new-ids` to enforce both requirements.

With `--time-column`, training times must all be earlier than test times. Overlapping times exit 1. The report's `requirement` names the active checks. The `status` is `FAIL` if any named requirement is violated, `PASS` if all are met, and `INFO` when no requirement was requested. The exit code is 1 exactly when `status` is `FAIL`.

Matching feature values are informational by default. Two independent records can have identical measurements, so their presence is not proof of leakage. Conversely, changed or augmented versions can have different values while sharing a source. ID quality matters.

## After a FAIL

Each failure needs a different fix. Change the split, not the check, and run the same command again.

- **Shared IDs** (`Shared IDs: 12`): the same source is in both files. Split again by the ID, so that all of a source's records go to one side (for example a grouped split on `source_id`), then rerun with `--require-new-ids`.
- **Shared feature rows** (`Exact shared feature rows: 1`): look at `Example shared feature rows` and decide whether they are real copies of one record or independent records that happen to match. Remove real copies, or put the records that belong together in one split. Coincidences can stay; without `--require-new-features` they don't fail the run.
- **Time overlap** (`Time order: training rows are not all earlier than test rows`): choose one cutoff date, put every row before it in the training file and every row from it onwards in the test file, then rerun with the same `--time-column`.

With the supplied files, `test-overlap.csv` fails because `person-01` and its `12,3` row are also in `train.csv`. `test-new-sources.csv` keeps `person-01` out of the test file, and the same check exits 0:

```text
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-overlap.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
python -m ml_failure_lab check-split examples/split-check/train.csv examples/split-check/test-new-sources.csv --id-column source_id --features measurement_a measurement_b --require-new-ids
```

A `PASS` only means that the requirements named in the report hold. It does not show that the evaluation as a whole is sound; see [Limits](#limits).

## Limits

This checks only identifiers and feature values in the columns you select. `1` and `1.0` match only with `--normalize-features`. It does not check approximate duplicates, whether labels were available at prediction time, fitted preprocessing, model selection or whether IDs were assigned correctly. Passing the selected ID requirement does not certify the whole evaluation.

Both files are processed in a streaming pass. The checker retains unique IDs, exact feature-row counts, optional class counts, and time bounds rather than complete row lists; memory use therefore grows with the number of distinct checked values. Very high-cardinality files can still require substantial memory. Blank checked features must be addressed explicitly before running the check. No new dependencies are needed.
