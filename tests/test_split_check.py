import csv
import json
import subprocess
import sys

import pytest

from ml_failure_lab.split_check import check_split, normalize_feature


def write_csv(path, rows, header=("source_id", "feature")):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_shared_ids_are_informational_unless_new_ids_are_required(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("private-A", "1"), ("private-B", "2")])
    test = write_csv(tmp_path / "test.csv", [("private-A", "1"), ("private-A", "1")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["status"] == "INFO"
    assert report["shared_ids"] == 1
    assert report["affected_test_rows"] == 2
    assert report["affected_test_fraction"] == 1.0
    assert report["exact_feature_overlap"] == {
        "distinct_shared_rows": 1,
        "affected_test_rows": 2,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 2,
        "examples": [["1"]],
    }
    assert report["shared_id_examples"] == ["private-A"]
    assert check_split(train, test, "source_id", require_new_ids=True)["status"] == "FAIL"


def test_duplicate_features_do_not_prove_shared_source_identity(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "1"), ("A", "1")])
    test = write_csv(tmp_path / "test.csv", [("B", "1"), ("B", "1"), ("C", "1")])
    report = check_split(train, test, "source_id", ["feature"], True)
    assert report["status"] == "PASS"
    assert report["shared_ids"] == 0
    assert report["exact_feature_overlap"]["matching_train_test_pairs"] == 6
    assert report["exact_feature_overlap"]["affected_test_rows"] == 3


def test_csv_matching_is_exact_and_supports_quoted_unicode(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("α,one", "1.0")])
    test = write_csv(tmp_path / "test.csv", [("α,one", "1")])
    report = check_split(train, test, "source_id", ["feature"])
    assert report["shared_ids"] == 1
    assert report["exact_feature_overlap"]["distinct_shared_rows"] == 0


def test_valid_multiline_fields_are_supported(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A\nB", "1"), ("C", "2")])
    test = write_csv(tmp_path / "test.csv", [("A\nB", "1"), ("D", "3")])
    report = check_split(train, test, "source_id", ["feature"], require_new_ids=True)
    assert report["status"] == "FAIL"
    assert report["shared_ids"] == 1
    assert report["train_rows"] == 2
    assert report["test_rows"] == 2


@pytest.mark.parametrize(
    "contents,match",
    [
        ("", "header"),
        ("source_id,source_id\nA,B\n", "unique header"),
        ("other,feature\nA,1\n", "missing columns"),
        ("source_id,feature\n", "nonempty"),
        ("source_id,feature\n ,1\n", "blank"),
        ("source_id,feature\nA\n", "malformed"),
        ("source_id,feature\nA,1,extra\n", "malformed"),
        ('source_id,feature\n"A\nB",1\nC,2,extra\n', "malformed CSV record at line 4"),
        ('source_id,feature\n"A\nB",1\nC, \n', "blank checked value at line 4"),
    ],
)
def test_invalid_input_is_not_reported_as_clean(tmp_path, contents, match):
    train = tmp_path / "train.csv"
    train.write_text(contents)
    test = write_csv(tmp_path / "test.csv", [("B", "1")])
    with pytest.raises(ValueError, match=match):
        check_split(train, test, "source_id", ["feature"])


@pytest.mark.parametrize("features", [None, ["feature"]])
def test_empty_test_split_is_rejected_before_computing_fractions(tmp_path, features):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [])
    with pytest.raises(ValueError, match="nonempty"):
        check_split(train, test, "source_id", features)


@pytest.mark.parametrize("features", [["feature", "feature"], ["source_id"]])
def test_feature_selection_excludes_ids_and_duplicate_columns(tmp_path, features):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    with pytest.raises(ValueError, match="unique"):
        check_split(path, path, "source_id", features)


@pytest.mark.parametrize(
    "same_id,require_new,expected", [(True, False, 0), (True, True, 1), (False, True, 0)]
)
def test_cli_returns_policy_exit_code_and_machine_readable_report(
    tmp_path, same_id, require_new, expected
):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [("A" if same_id else "B", "2")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--json",
    ]
    if require_new:
        args.append("--require-new-ids")
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    assert result.returncode == expected, result.stderr
    report = json.loads(result.stdout)
    assert report["shared_ids"] == int(same_id)
    assert report["affected_test_fraction"] == float(same_id)
    assert report["exact_feature_overlap"] is None


def test_cli_reports_each_overlap_as_a_share_of_all_test_rows(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "red"), ("A", "red")])
    test = write_csv(tmp_path / "test.csv", [("A", "blue"), ("A", "green"), ("B", "red")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=True)
    assert "Test rows with shared IDs: 2 (66.7%)" in result.stdout.splitlines()
    assert "Test rows with matching features: 1 (33.3%)" in result.stdout.splitlines()

    result = subprocess.run([*args, "--json"], text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report["affected_test_fraction"] == pytest.approx(2 / 3)
    assert report["exact_feature_overlap"]["affected_test_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "test_row,flags,requirement,status,exit_code",
    [
        (("B", "1"), [], "inspect only", "INFO", 0),
        (("B", "1"), ["--require-new-features"], "new feature rows", "FAIL", 1),
        (("B", "2"), ["--require-new-features"], "new feature rows", "PASS", 0),
        (
            ("B", "1"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "FAIL",
            1,
        ),
        (
            ("A", "2"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "FAIL",
            1,
        ),
        (
            ("B", "2"),
            ["--require-new-ids", "--require-new-features"],
            "new IDs and new feature rows",
            "PASS",
            0,
        ),
    ],
)
def test_cli_require_new_features_reports_policy_status(
    tmp_path, test_row, flags, requirement, status, exit_code
):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    test = write_csv(tmp_path / "test.csv", [test_row])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(test),
            "--id-column",
            "source_id",
            "--features",
            "feature",
            "--json",
            *flags,
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == exit_code, result.stderr
    report = json.loads(result.stdout)
    assert report["requirement"] == requirement
    assert report["status"] == status
    assert report["exact_feature_overlap"]["distinct_shared_rows"] == int(test_row[1] == "1")


def test_cli_require_new_features_without_feature_columns_exits_two(tmp_path):
    missing = tmp_path / "missing.csv"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(missing),
            str(missing),
            "--id-column",
            "source_id",
            "--require-new-features",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "needs feature columns" in result.stderr
    assert "Traceback" not in result.stderr


def test_require_new_features_uses_normalized_feature_rows(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", " New  York ")])
    test = write_csv(tmp_path / "test.csv", [("B", "new york")])
    exact = check_split(train, test, "source_id", ["feature"], require_new_features=True)
    normalized = check_split(
        train, test, "source_id", ["feature"], normalize_features=True, require_new_features=True
    )
    assert exact["status"] == "PASS"
    assert normalized["status"] == "FAIL"


def test_cli_invalid_csv_exits_two_without_traceback(tmp_path):
    train = write_csv(tmp_path / "train.csv", [("A", "1")])
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml_failure_lab",
            "check-split",
            str(train),
            str(train),
            "--id-column",
            "missing",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "missing columns" in result.stderr
    assert "Traceback" not in result.stderr


def test_two_feature_columns_are_compared_as_complete_rows(tmp_path):
    header = ("source_id", "color", "size")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "red", "small"),
            ("train-2", "blue", "large"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("test-1", "red", "large"),
            ("test-2", "blue", "small"),
        ],
        header=header,
    )

    report = check_split(train, test, "source_id", ["color", "size"])

    assert report["shared_ids"] == 0
    assert report["affected_test_fraction"] == 0.0
    assert report["exact_feature_overlap"] == {
        "distinct_shared_rows": 0,
        "affected_test_rows": 0,
        "affected_test_fraction": 0.0,
        "matching_train_test_pairs": 0,
        "examples": [],
    }


def test_repeated_complete_feature_rows_are_counted(tmp_path):
    header = ("source_id", "color", "size")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "red", "small"),
            ("train-2", "red", "small"),
            ("train-3", "blue", "large"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [
            ("test-1", "red", "small"),
            ("test-2", "red", "small"),
            ("test-3", "green", "small"),
        ],
        header=header,
    )

    report = check_split(train, test, "source_id", ["color", "size"])

    assert report["shared_ids"] == 0
    assert report["exact_feature_overlap"] == {
        "distinct_shared_rows": 1,
        "affected_test_rows": 2,
        "affected_test_fraction": 2 / 3,
        "matching_train_test_pairs": 4,
        "examples": [["red", "small"]],
    }


def test_streamed_counts_preserve_repeated_ids_and_feature_rows_on_both_sides(tmp_path):
    train = write_csv(
        tmp_path / "train.csv",
        [("A", "red"), ("A", "red"), ("B", "blue")],
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("A", "red"), ("C", "red"), ("C", "blue")],
    )

    report = check_split(train, test, "source_id", ["feature"])

    assert report["train_rows"] == 3
    assert report["test_rows"] == 3
    assert report["shared_ids"] == 1
    assert report["affected_test_rows"] == 1
    assert report["affected_test_fraction"] == pytest.approx(1 / 3)
    assert report["exact_feature_overlap"] == {
        "distinct_shared_rows": 2,
        "affected_test_rows": 3,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 5,
        "examples": [["blue"], ["red"]],
    }


def test_time_column_reports_latest_train_and_earliest_test(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv",
        [
            ("train-1", "1", "2026-01-01"),
            ("train-2", "2", "2026-03-15T12:00:00Z"),
        ],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("test-1", "3", "2026-04-01T08:00:00+02:00")],
        header=header,
    )

    report = check_split(train, test, "source_id", ["feature"], time_column="observed_at")

    assert report["time_order"]["column"] == "observed_at"
    assert report["time_order"]["latest_train"] == "2026-03-15T12:00:00+00:00"
    assert report["time_order"]["earliest_test"] == "2026-04-01T06:00:00+00:00"
    assert report["time_order"]["overlapping"] is False


def test_overlapping_time_ranges_are_reported(tmp_path):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(tmp_path / "train.csv", [("train-1", "1", "2026-05-01")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "2", "2026-05-01")], header=header)

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["time_order"]["overlapping"] is True
    assert report["time_order"]["latest_train"] == report["time_order"]["earliest_test"]


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_exits_one_when_timestamps_tie_across_the_split(tmp_path, as_json):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv", [("train-1", "1", "2026-05-01T00:00:00Z")], header=header
    )
    test = write_csv(
        tmp_path / "test.csv", [("test-1", "2", "2026-05-01T00:00:00Z")], header=header
    )
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--time-column",
        "observed_at",
    ]
    if as_json:
        args.append("--json")

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 1, result.stderr
    assert "Traceback" not in result.stderr
    if as_json:
        report = json.loads(result.stdout)
        assert report["time_order"]["overlapping"] is True
        assert report["time_order"]["latest_train"] == report["time_order"]["earliest_test"]


def test_label_distribution_reports_counts_and_rare_classes_missing_from_test(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "common"), ("c", "3", "rare")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("d", "4", "common"), ("e", "5", "common")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label")

    assert report["label_distribution"] == {
        "column": "label",
        "train_counts": {"common": 2, "rare": 1},
        "test_counts": {"common": 2},
        "missing_in_test": ["rare"],
        "missing_in_train": [],
    }
    assert report["status"] == "INFO"


def test_label_distribution_reports_classes_missing_from_training(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(tmp_path / "train.csv", [("a", "1", "common")], header=header)
    test = write_csv(
        tmp_path / "test.csv",
        [("b", "2", "common"), ("c", "3", "new-class")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label")

    assert report["label_distribution"]["missing_in_test"] == []
    assert report["label_distribution"]["missing_in_train"] == ["new-class"]


def test_label_column_is_distinct_from_ids_features_and_time(tmp_path):
    header = ("source_id", "feature", "label", "observed_at")
    path = write_csv(tmp_path / "data.csv", [("a", "1", "yes", "2026-01-01")], header=header)
    with pytest.raises(ValueError, match="label column must be its own column"):
        check_split(path, path, "source_id", ["feature"], label_column="feature")
    with pytest.raises(ValueError, match="label column must be its own column"):
        check_split(path, path, "source_id", time_column="observed_at", label_column="observed_at")


def test_without_a_label_column_the_report_carries_null_label_distribution(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    report = check_split(path, path, "source_id")
    assert "label_distribution" in report
    assert report["label_distribution"] is None


def test_cli_label_distribution_is_json_and_null_without_label_column(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv", [("a", "1", "common"), ("b", "2", "rare")], header=header
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
    ]

    without_labels = subprocess.run(
        [*base_args, "--json"], text=True, capture_output=True, check=False
    )
    with_labels = subprocess.run(
        [*base_args, "--label-column", "label", "--json"],
        text=True,
        capture_output=True,
        check=False,
    )
    text_without_labels = subprocess.run(base_args, text=True, capture_output=True, check=False)

    assert without_labels.returncode == 0
    assert with_labels.returncode == 0
    assert text_without_labels.returncode == 0
    report_without = json.loads(without_labels.stdout)
    report_with = json.loads(with_labels.stdout)
    assert "label_distribution" in report_without
    assert report_without["label_distribution"] is None
    assert {key: value for key, value in report_with.items() if key != "label_distribution"} == {
        key: value for key, value in report_without.items() if key != "label_distribution"
    }
    assert report_with["label_distribution"] == {
        "column": "label",
        "train_counts": {"common": 1, "rare": 1},
        "test_counts": {"common": 1},
        "missing_in_test": ["rare"],
        "missing_in_train": [],
    }
    assert "Label column:" not in text_without_labels.stdout
    assert "class counts:" not in text_without_labels.stdout
    assert "Classes missing" not in text_without_labels.stdout


def test_require_all_classes_fails_when_a_class_is_missing_from_test(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "FAIL"
    assert report["requirement"] == "all classes in both splits"


def test_require_all_classes_fails_when_a_class_is_missing_from_train(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(tmp_path / "train.csv", [("a", "1", "common")], header=header)
    test = write_csv(
        tmp_path / "test.csv",
        [("b", "2", "common"), ("c", "3", "new-class")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "FAIL"
    assert report["label_distribution"]["missing_in_train"] == ["new-class"]


def test_require_all_classes_passes_when_both_splits_have_the_same_classes(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [("c", "3", "common"), ("d", "4", "rare")],
        header=header,
    )

    report = check_split(train, test, "source_id", label_column="label", require_all_classes=True)

    assert report["status"] == "PASS"
    assert report["requirement"] == "all classes in both splits"


def test_require_all_classes_without_a_label_column_raises(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("a", "1")])
    with pytest.raises(ValueError, match="require_all_classes needs a label column"):
        check_split(path, path, "source_id", require_all_classes=True)


def test_cli_require_all_classes_exits_1_when_a_class_is_missing(tmp_path):
    header = ("source_id", "feature", "label")
    train = write_csv(
        tmp_path / "train.csv",
        [("a", "1", "common"), ("b", "2", "rare")],
        header=header,
    )
    test = write_csv(tmp_path / "test.csv", [("c", "3", "common")], header=header)
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--label-column",
        "label",
        "--require-all-classes",
        "--json",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["status"] == "FAIL"


def test_cli_require_all_classes_without_label_column_exits_2(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("a", "1")])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(path),
        str(path),
        "--id-column",
        "source_id",
        "--require-all-classes",
    ]

    result = subprocess.run(args, text=True, capture_output=True, check=False)

    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_without_a_time_column_the_report_carries_no_time_order(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    assert check_split(path, path, "source_id")["time_order"] is None


@pytest.mark.parametrize("contents", ["not-a-date", "2026-13-01", "2026-01-32", "31/01/2026"])
def test_unreadable_timestamps_name_the_line(tmp_path, contents):
    header = ("source_id", "feature", "observed_at")
    train = write_csv(
        tmp_path / "train.csv", [("A", "1", "2026-01-01"), ("B", "2", contents)], header=header
    )
    test = write_csv(tmp_path / "test.csv", [("C", "3", "2026-02-01")], header=header)

    with pytest.raises(ValueError, match="unreadable timestamp .* at line 3"):
        check_split(train, test, "source_id", time_column="observed_at")


def test_time_column_cannot_repeat_a_checked_column(tmp_path):
    path = write_csv(tmp_path / "data.csv", [("A", "1")])
    with pytest.raises(ValueError, match="own column"):
        check_split(path, path, "source_id", ["feature"], time_column="feature")


def test_bom_and_crlf_csv_matches_plain_utf8(tmp_path):
    # A UTF-8 BOM before the header and Windows line endings must not change
    # how the first column or a non-ASCII quoted ID is read (issue #37).
    bom_path = tmp_path / "bom.csv"
    bom_path.write_bytes(b"\xef\xbb\xbf" + 'source_id,feature\r\n"café,α",ok\r\n'.encode())
    plain_path = tmp_path / "plain.csv"
    plain_path.write_text('source_id,feature\n"café,α",ok\n', encoding="utf-8")
    test = write_csv(tmp_path / "test.csv", [("café,α", "ok")])

    bom_report = check_split(bom_path, test, "source_id", ["feature"])
    plain_report = check_split(plain_path, test, "source_id", ["feature"])

    assert bom_report == plain_report
    assert bom_report["train_rows"] == 1
    assert bom_report["shared_ids"] == 1
    assert bom_report["affected_test_rows"] == 1


def time_split(tmp_path, train_day, test_day, train_id="train-1", test_id="test-1"):
    header = ("source_id", "observed_at")
    train = write_csv(tmp_path / "train.csv", [(train_id, train_day)], header=header)
    test = write_csv(tmp_path / "test.csv", [(test_id, test_day)], header=header)
    return train, test


def test_time_order_failure_sets_status_and_requirement(tmp_path):
    train, test = time_split(tmp_path, "2026-05-02", "2026-05-01")

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["requirement"] == "time order"
    assert report["status"] == "FAIL"


def test_time_order_pass_sets_status(tmp_path):
    train, test = time_split(tmp_path, "2026-05-01", "2026-05-02")

    report = check_split(train, test, "source_id", time_column="observed_at")

    assert report["requirement"] == "time order"
    assert report["status"] == "PASS"


@pytest.mark.parametrize(
    ("train_day", "test_id", "status"),
    [
        ("2026-05-01", "test-1", "PASS"),
        ("2026-05-03", "test-1", "FAIL"),
        ("2026-05-01", "train-1", "FAIL"),
    ],
)
def test_combined_requirements_fail_if_either_is_violated(tmp_path, train_day, test_id, status):
    train, test = time_split(tmp_path, train_day, "2026-05-02", test_id=test_id)

    report = check_split(train, test, "source_id", require_new_ids=True, time_column="observed_at")

    assert report["requirement"] == "new IDs and time order"
    assert report["status"] == status


def test_cli_exit_code_matches_json_status_for_time_order(tmp_path):
    train, test = time_split(tmp_path, "2026-05-02", "2026-05-01")
    args = ["check-split", str(train), str(test), "--id-column", "source_id"]
    args += ["--time-column", "observed_at", "--json"]

    result = subprocess.run(
        [sys.executable, "-m", "ml_failure_lab", *args],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "FAIL"


@pytest.mark.parametrize(
    ("train_ids", "test_ids", "expected"),
    [
        (["a", "b"], ["c", "d"], []),
        (
            ["id-c", "id-a", "id-b", "train-only"],
            ["id-b", "id-c", "id-a", "test-only"],
            ["id-a", "id-b", "id-c"],
        ),
        (
            ["id-7", "id-2", "id-5", "id-1", "id-6", "id-3", "id-4"],
            ["id-4", "id-6", "id-1", "id-3", "id-7", "id-2", "id-5", "id-0"],
            ["id-1", "id-2", "id-3", "id-4", "id-5"],
        ),
    ],
)
def test_shared_id_examples_are_sorted_and_capped_at_five(tmp_path, train_ids, test_ids, expected):
    train = write_csv(tmp_path / "train.csv", [(identifier, "1") for identifier in train_ids])
    test = write_csv(tmp_path / "test.csv", [(identifier, "2") for identifier in test_ids])

    report = check_split(train, test, "source_id")

    assert report["shared_id_examples"] == expected


@pytest.mark.parametrize(
    ("test_ids", "expected"),
    [
        (["id-c", "id-d"], []),
        (["id-b", "id-a"], ["id-a", "id-b"]),
    ],
)
def test_cli_json_and_text_report_shared_id_examples(tmp_path, test_ids, expected):
    train = write_csv(tmp_path / "train.csv", [("id-a", "1"), ("id-b", "2")])
    test = write_csv(tmp_path / "test.csv", [(identifier, "3") for identifier in test_ids])
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
    ]

    json_result = subprocess.run(
        [*base_args, "--json"], text=True, capture_output=True, check=False
    )
    text_result = subprocess.run(base_args, text=True, capture_output=True, check=False)

    assert json_result.returncode == 0, json_result.stderr
    assert text_result.returncode == 0, text_result.stderr
    assert json.loads(json_result.stdout)["shared_id_examples"] == expected

    lines = text_result.stdout.splitlines()
    shared_line_index = lines.index(f"Shared IDs: {len(expected)}")
    if expected:
        assert lines[shared_line_index + 1] == f"Example shared IDs: {', '.join(expected)}"
    else:
        assert "Example shared IDs:" not in text_result.stdout


def test_normalize_features_matches_rows_that_differ_only_by_case_and_spacing(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith ", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice  smith", "nyc")], header=header)

    exact = check_split(train, test, "source_id", ["name", "city"])
    normalized = check_split(train, test, "source_id", ["name", "city"], normalize_features=True)

    assert exact["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert normalized["exact_feature_overlap"] == {
        "distinct_shared_rows": 1,
        "affected_test_rows": 1,
        "affected_test_fraction": 1.0,
        "matching_train_test_pairs": 1,
        "examples": [["alice smith", "nyc"]],
    }


def test_normalize_features_does_not_match_rows_that_still_differ(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice smyth", "nyc")], header=header)

    report = check_split(train, test, "source_id", ["name", "city"], normalize_features=True)

    assert report["exact_feature_overlap"]["distinct_shared_rows"] == 0


def test_cli_normalize_features_flag_is_used_in_json_and_text_output(tmp_path):
    header = ("source_id", "name", "city")
    train = write_csv(tmp_path / "train.csv", [("train-1", "Alice Smith ", "NYC")], header=header)
    test = write_csv(tmp_path / "test.csv", [("test-1", "alice  smith", "nyc")], header=header)
    base_args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "name",
        "city",
        "--json",
    ]

    exact = subprocess.run(base_args, text=True, capture_output=True, check=False)
    normalized = subprocess.run(
        [*base_args, "--normalize-features"], text=True, capture_output=True, check=False
    )
    text = subprocess.run(
        [*base_args[:-1], "--normalize-features"], text=True, capture_output=True, check=False
    )

    assert exact.returncode == 0, exact.stderr
    assert normalized.returncode == 0, normalized.stderr
    assert text.returncode == 0, text.stderr
    assert json.loads(exact.stdout)["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert json.loads(normalized.stdout)["exact_feature_overlap"]["distinct_shared_rows"] == 1
    assert "Exact shared feature rows (normalized): 1" in text.stdout


def test_feature_overlap_examples_are_capped_and_follow_requested_column_order(tmp_path):
    header = ("source_id", "color", "rank")
    features = [
        (" Blue ", "7"),
        ("Red", "2"),
        ("Green", "6"),
        ("Red", "5"),
        ("Green", "1"),
        (" Blue ", "4"),
        ("Red", "3"),
    ]
    train = write_csv(
        tmp_path / "train.csv",
        [(f"train-{i}", *row) for i, row in enumerate(features)],
        header=header,
    )
    test = write_csv(
        tmp_path / "test.csv",
        [(f"test-{i}", *row) for i, row in enumerate(reversed(features))]
        + [("duplicate", "Green", "1")],
        header=header,
    )

    overlap = check_split(train, test, "source_id", ["rank", "color"])["exact_feature_overlap"]

    assert overlap["distinct_shared_rows"] == 7
    assert overlap["affected_test_rows"] == 8
    assert overlap["examples"] == [
        ["1", "Green"],
        ["2", "Red"],
        ["3", "Red"],
        ["4", " Blue "],
        ["5", "Red"],
    ]


@pytest.mark.parametrize(
    ("test_value", "normalize", "expected"),
    [
        ("blue", False, []),
        (" Red\nblue ", False, [[" Red\nblue "]]),
        ("red blue", True, [["red blue"]]),
    ],
)
def test_cli_reports_shared_feature_examples_in_json_and_text(
    tmp_path, test_value, normalize, expected
):
    train = write_csv(tmp_path / "train.csv", [("train", " Red\nblue ")])
    test = write_csv(tmp_path / "test.csv", [("test", test_value)])
    argv = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
    ]
    if normalize:
        argv.append("--normalize-features")

    json_result = subprocess.run([*argv, "--json"], text=True, capture_output=True, check=True)
    text_result = subprocess.run(argv, text=True, capture_output=True, check=True)

    assert json.loads(json_result.stdout)["exact_feature_overlap"]["examples"] == expected
    matching = [
        line
        for line in text_result.stdout.splitlines()
        if line.startswith("Example shared feature rows:")
    ]
    assert matching == (
        [f"Example shared feature rows: {json.dumps(expected)}"] if expected else []
    )


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("1", "1.0", 1),
        ("100", "100.0", 1),
        ("1e309", "10e308", 1),
        ("1e999999999", "10e999999998", 1),
        ("1e-999999999", "10e-1000000000", 1),
        ("1e999999999", "2e999999999", 0),
        ("0.50", "0.5", 1),
        ("1a", "1", 0),
        ("1__0", "10", 0),
        ("_10", "10", 0),
        ("10_", "10", 0),
        ("1_0", "10", 1),
        ("0.5", "0.50001", 0),
        ("-0.00", "0", 1),
        ("1e2", "100.00", 1),
        ("NaN", "1", 0),
        ("inf", "Infinity", 0),
        ("123456789012345678901234567890", "123456789012345678901234567891", 0),
    ],
)
def test_numeric_feature_normalization(tmp_path, left, right, expected):
    train = write_csv(tmp_path / "train.csv", [("1", left, "1")], ("id", "feature", "label"))
    test = write_csv(tmp_path / "test.csv", [("1.0", right, "1.0")], ("id", "feature", "label"))
    exact = check_split(train, test, "id", ["feature"], label_column="label")
    normalized = check_split(
        train, test, "id", ["feature"], label_column="label", normalize_features=True
    )
    assert exact["exact_feature_overlap"]["distinct_shared_rows"] == 0
    assert normalized["exact_feature_overlap"]["distinct_shared_rows"] == expected
    assert normalized["shared_ids"] == 0
    assert normalized["label_distribution"]["missing_in_test"] == ["1"]


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("1.00", "1", "1"),
        ("100", "100.0", "100"),
        ("10", "10.0", "10"),
        ("1e309", "10e308", "1" + "0" * 309),
        ("1e999999999", "10e999999998", "1E+999999999"),
        ("1e-999999999", "10e-1000000000", "1E-999999999"),
    ],
)
def test_cli_numeric_normalization_json(tmp_path, left, right, expected):
    train = write_csv(tmp_path / "train.csv", [("A", left)])
    test = write_csv(tmp_path / "test.csv", [("B", right)])
    args = [
        sys.executable,
        "-m",
        "ml_failure_lab",
        "check-split",
        str(train),
        str(test),
        "--id-column",
        "source_id",
        "--features",
        "feature",
        "--json",
    ]
    result = subprocess.run(
        [*args, "--normalize-features"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    overlap = json.loads(result.stdout)["exact_feature_overlap"]
    assert overlap["distinct_shared_rows"] == 1
    assert overlap["examples"] == [[expected]]
    text_result = subprocess.run(
        [*args[:-1], "--normalize-features"], capture_output=True, text=True, check=False
    )
    assert text_result.returncode == 0, text_result.stderr
    assert f"Example shared feature rows: {json.dumps([[expected]])}" in text_result.stdout


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1e309", "1" + "0" * 309),
        ("1e1000", "1" + "0" * 1000),
        ("1e1001", "1E+1001"),
        ("1e-1000", "0." + "0" * 999 + "1"),
        ("1e-1001", "1E-1001"),
        ("1e999999999", "1E+999999999"),
        ("10e999999998", "1E+999999999"),
        ("1e-999999999", "1E-999999999"),
        ("10e-1000000000", "1E-999999999"),
        ("-2.50e999999999", "-2.5E+999999999"),
        ("0e999999999", "0"),
        ("NaN", "nan"),
        ("INF", "inf"),
    ],
)
def test_normalize_feature_extreme_exponents(value, expected):
    assert normalize_feature(value) == expected


@pytest.mark.parametrize("stamp", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"])
def test_timestamp_outside_utc_range_reports_csv_location(tmp_path, stamp):
    train = write_csv(tmp_path / "train.csv", [("A", stamp)], header=("id", "time"))
    test = write_csv(tmp_path / "test.csv", [("B", "2026-01-01")], header=("id", "time"))
    with pytest.raises(ValueError, match=r"train\.csv: unreadable timestamp .* at line 2"):
        check_split(train, test, "id", time_column="time")
