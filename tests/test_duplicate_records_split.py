import pytest

from ml_failure_lab.cases import duplicate_records_split


def test_check_rejects_random_split_and_accepts_deduplicated_split():
    rows = duplicate_records_split.samples()

    bad_train, bad_test = duplicate_records_split.random_row_split(rows)
    fixed_train, fixed_test = duplicate_records_split.dedupe_then_split(rows)

    # The incorrect split must expose the same canonical record on both sides.
    assert duplicate_records_split.shared_records(bad_train, bad_test)

    # The corrected split must keep every canonical record on one side.
    assert duplicate_records_split.shared_records(fixed_train, fixed_test) == set()

    with pytest.raises(ValueError):
        duplicate_records_split.verify("bad")

    duplicate_records_split.verify("fixed")


def test_canonical_ignores_case_and_whitespace():
    row = duplicate_records_split.ProductRecord("Aurora Desk Lamp", "Lighting", 42.0, 1.8, 0)
    variant = duplicate_records_split.ProductRecord(
        "  aurora   desk  LAMP ", " lighting ", 42.0, 1.8, 0
    )

    assert duplicate_records_split.canonical(variant) == duplicate_records_split.canonical(row)


def test_deduplicated_split_keeps_enough_test_rows():
    rows = duplicate_records_split.samples()
    fixed_train, fixed_test = duplicate_records_split.dedupe_then_split(rows)

    assert len(fixed_test) >= 3
    # Every copy of a canonical record stays on one side, so a repeated record
    # is never counted once in training and once in testing.
    sides: dict[tuple, set[str]] = {}
    for side, part in (("train", fixed_train), ("test", fixed_test)):
        for row in part:
            sides.setdefault(duplicate_records_split.canonical(row), set()).add(side)
    assert {key: len(where) for key, where in sides.items() if len(where) > 1} == {}


def test_measure_separates_duplicated_test_rows_from_new_ones():
    rows = duplicate_records_split.samples()
    train, test = duplicate_records_split.random_row_split(rows)
    result = duplicate_records_split.measure("bad", train, test)

    shared = duplicate_records_split.shared_records(train, test)
    expected = sum(1 for row in test if duplicate_records_split.canonical(row) in shared)

    assert result["shared_records"] == len(shared)
    assert result["affected_test_rows"] == expected
    assert result["accuracy_duplicated"] == duplicate_records_split.accuracy(
        train, [row for row in test if duplicate_records_split.canonical(row) in shared]
    )


def test_measure_reports_zero_accuracy_for_duplicated_rows():
    train = [duplicate_records_split.ProductRecord("Aurora Desk Lamp", "Lighting", 42.0, 1.8, 0)]
    duplicated = [
        duplicate_records_split.ProductRecord("aurora  desk lamp", "LIGHTING", 42.0, 1.8, 1)
    ]

    result = duplicate_records_split.measure("bad", train, duplicated)

    # A score of 0.0 on the copied rows must print as 0.0, not as n/a.
    assert result["affected_test_rows"] == 1
    assert result["accuracy_duplicated"] == 0.0


def test_splits_are_reproducible():
    rows = duplicate_records_split.samples()

    first = [row.name for row in duplicate_records_split.random_row_split(rows)[0]]
    second = [row.name for row in duplicate_records_split.random_row_split(rows)[0]]
    assert first == second

    first = [row.name for row in duplicate_records_split.dedupe_then_split(rows)[0]]
    second = [row.name for row in duplicate_records_split.dedupe_then_split(rows)[0]]
    assert first == second


def test_both_splits_are_nontrivial():
    rows = duplicate_records_split.samples()
    for split in (
        duplicate_records_split.random_row_split,
        duplicate_records_split.dedupe_then_split,
    ):
        train, test = split(rows)
        assert train and test
