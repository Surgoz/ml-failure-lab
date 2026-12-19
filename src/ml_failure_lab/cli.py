import argparse
import csv
import json
from pathlib import Path

from ml_failure_lab.registry import CASES
from ml_failure_lab.split_check import check_split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and inspect small ML evaluation failures.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List runnable cases")
    split_parser = commands.add_parser("check-split", help="Inspect your train/test CSV files")
    split_parser.add_argument("train", type=Path)
    split_parser.add_argument("test", type=Path)
    split_parser.add_argument("--id-column", required=True)
    split_parser.add_argument(
        "--features", nargs="+", default=[], help="Compare columns and show up to five shared rows"
    )
    split_parser.add_argument("--require-new-ids", action="store_true")
    split_parser.add_argument(
        "--require-new-features",
        action="store_true",
        help="Fail when selected feature rows overlap (needs --features)",
    )
    split_parser.add_argument(
        "--time-column",
        help="Timestamp column where training rows must be earlier than test rows",
    )
    split_parser.add_argument(
        "--label-column",
        help="Class label column to compare across training and test splits",
    )
    split_parser.add_argument(
        "--require-all-classes",
        action="store_true",
        help="Fail when any class is missing from either split (needs --label-column)",
    )
    split_parser.add_argument(
        "--normalize-features",
        action="store_true",
        help="Match feature rows by normalized text and equivalent finite numeric values",
    )
    split_parser.add_argument("--json", action="store_true")
    run_parser = commands.add_parser("run", help="Compare the incorrect and corrected approaches")
    run_parser.add_argument("case", choices=CASES)
    run_parser.add_argument("--json", action="store_true", help="Print structured measurements")
    verify_parser = commands.add_parser("verify", help="Check a case's declared requirement")
    verify_parser.add_argument("case", choices=CASES)
    verify_parser.add_argument("--approach", choices=["bad", "fixed"], required=True)
    verify_parser.add_argument(
        "--json", action="store_true", help="Print a structured check result"
    )
    args = parser.parse_args(argv)
    if args.command == "check-split":
        try:
            result = check_split(
                args.train,
                args.test,
                args.id_column,
                args.features,
                args.require_new_ids,
                args.time_column,
                label_column=args.label_column,
                normalize_features=args.normalize_features,
                require_all_classes=args.require_all_classes,
                require_new_features=args.require_new_features,
            )
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            parser.exit(2, f"Invalid split input: {error}\n")
        time_order = result["time_order"]
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"{result['status']}: {result['requirement']}")
            print(f"Shared IDs: {result['shared_ids']}")
            if result["shared_id_examples"]:
                print(f"Example shared IDs: {', '.join(result['shared_id_examples'])}")
            print(
                f"Test rows with shared IDs: {result['affected_test_rows']} "
                f"({result['affected_test_fraction']:.1%})"
            )
            overlap = result["exact_feature_overlap"]
            if overlap is not None:
                feature_label = (
                    "Exact shared feature rows (normalized)"
                    if args.normalize_features
                    else "Exact shared feature rows"
                )
                print(f"{feature_label}: {overlap['distinct_shared_rows']}")
                print(
                    f"Test rows with matching features: {overlap['affected_test_rows']} "
                    f"({overlap['affected_test_fraction']:.1%})"
                )
                if overlap["examples"]:
                    print(f"Example shared feature rows: {json.dumps(overlap['examples'])}")
            if time_order is not None:
                print(f"Latest training time: {time_order['latest_train']}")
                print(f"Earliest test time: {time_order['earliest_test']}")
                if time_order["overlapping"]:
                    print("Time order: training rows are not all earlier than test rows")
            labels = result.get("label_distribution")
            if labels is not None:
                print(f"Label column: {labels['column']}")
                for split_name in ("train_counts", "test_counts"):
                    heading = "Training" if split_name == "train_counts" else "Test"
                    print(f"{heading} class counts:")
                    for label, count in labels[split_name].items():
                        print(f"  {json.dumps(label, ensure_ascii=False)}: {count}")
                print(
                    "Classes missing from test: "
                    + json.dumps(labels["missing_in_test"], ensure_ascii=False)
                )
                print(
                    "Classes missing from training: "
                    + json.dumps(labels["missing_in_train"], ensure_ascii=False)
                )
            print(result["limitation"])
        return int(result["status"] == "FAIL")
    if args.command == "list":
        for name in CASES:
            print(name)
        return 0
    case = CASES[args.case]
    if args.command == "verify":
        status = "PASS"
        reason = args.case + " meets its declared requirement."
        try:
            case.verify(args.approach)
        except ValueError as error:
            status = "FAIL"
            reason = str(error)
        if args.json:
            print(
                json.dumps(
                    {
                        "case": args.case,
                        "approach": args.approach,
                        "status": status,
                        "reason": reason,
                    },
                    indent=2,
                )
            )
        else:
            print(f"{status}: {reason}")
        return int(status == "FAIL")
    result = case.run()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["question"])
        print()
        for row in result["measurements"]:
            print(" | ".join(f"{key}={value}" for key, value in row.items()))
        print("\nRequirement: " + result["requirement"])
        print(result["interpretation"])
        print("\nLimit: " + result["limitation"])
    return 0
