# Exact duplicate records across the split

## Question

Does the evaluation measure performance on records that do not appear in training, when the same record is stored twice under different spellings?

## The fixture

The case builds sixteen product records. Twelve are distinct products. Four are copies of a product with different spelling: the name or the category changes case, gains a double space or gains padding, and the price and weight stay the same.

A canonical record is the normalised form of a row: `strip`, collapse inner whitespace, `casefold` the text fields, and round the numbers. One helper, `canonical`, produces it. The duplication check and the split correction both call that helper, so they cannot disagree about what counts as the same record.

The fixture is synthetic and runs on a CPU in well under a second.

## Incorrect approach: a plain row split

The incorrect approach shuffles the sixteen rows and takes the first half for training and the second half for testing. A repeated record can then land in both halves, because the two copies are separate rows.

A one-nearest-neighbour classifier predicts the label of the closest training row by price and weight. When a test row is an exact copy of a training row, the nearest neighbour is that copy, so the prediction repeats a stored label. The score on those rows answers a different question from the score on new records.

## Correction: group the canonical records, then split

The corrected approach collects one entry per canonical record, splits that list, and then assigns every copy of a record to the side chosen for it. Duplicates stay together, so no record is counted in both splits.

The check returns the intersection of the canonical training and test records. A nonempty intersection fails for a task about unseen records.

## When duplicates are expected and harmless

An exact duplicate is not always a leak. The same reading can be recorded twice when the task treats each measurement as its own event, for example two runs of the same test or two visits by the same customer. The evaluation then asks about events, not distinct records, and the repeated rows belong to the population being measured.

Duplicates matter when the task asks about records the model has never seen: recommend a new product, score a new document, or predict for a new customer. The requirement follows from the question, not from the data alone. Decide which question the evaluation answers before changing the split.

## Run the case

```text
python -m ml_failure_lab run duplicate-records-split
python -m ml_failure_lab verify duplicate-records-split --approach bad
python -m ml_failure_lab verify duplicate-records-split --approach fixed
```

## Output

Exact output of `python -m ml_failure_lab run duplicate-records-split`:

```text
Does this evaluation measure performance on records that do not appear in training, when exact duplicates cross the split?

approach=bad | train_rows=8 | test_rows=8 | shared_records=3 | affected_test_rows=3 | accuracy_duplicated=1.0 | accuracy_new=0.0
approach=fixed | train_rows=8 | test_rows=8 | shared_records=0 | affected_test_rows=0 | accuracy_duplicated=n/a | accuracy_new=0.12

Requirement: Each canonical record, after normalising case and whitespace, must appear on one side of the split only when evaluating unseen records.
A plain row split can place the same record, spelled differently, in both splits. A nearest-neighbour model then returns the stored training label for those test rows, so the score mixes memorised records with genuinely new ones. Grouping the canonical records before splitting keeps every copy on one side.

Limit: This toy fixture demonstrates one split requirement. It does not show that duplicates always inflate a score, and it does not replace a check of the real data. Duplicates can be expected and harmless when repeated measurements are separate events in the task.
```

The `bad` split shares three canonical records and puts three test rows against their own copies. The `fixed` split shares none. The two accuracy columns compare the test rows that are copies of a training row with the test rows that are not.

The scores belong to this fixture and its labels. The corrected split does not promise a higher score: it changes which rows the score describes.

## Tests

`tests/test_duplicate_records_split.py` checks that the `bad` split shares canonical records and that the `fixed` split shares none. It checks that `verify("bad")` raises and `verify("fixed")` passes. It also checks that the canonical form ignores case and whitespace, that the corrected split keeps at least a few test rows, that every copy of a record stays on one side, and that both splits are reproducible.

The tests do not assert that the duplicated rows score higher than the new rows. That comparison holds for this fixture and seed, not for every dataset.

## Limitations

This is a small synthetic example about one requirement of a split. It compares only the name, category, price and weight after normalisation; it does not detect near duplicates, renamed products with changed prices, or duplicates that differ in an unselected column. Real data needs a rule for which columns identify a record, and that rule belongs in the data contract.
