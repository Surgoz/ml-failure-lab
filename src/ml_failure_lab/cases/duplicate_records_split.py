"""Exact duplicate records must not appear in both training and test data."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProductRecord:
    name: str
    category: str
    price: float
    weight: float
    label: int


def canonical(record: ProductRecord) -> tuple[str, str, float, float]:
    """Normalise the descriptive fields so spellings of one record compare equal.

    Both the duplication check and the split correction call this helper, so a
    change to the normalisation rules cannot make them disagree.
    """
    return (
        " ".join(record.name.split()).casefold(),
        " ".join(record.category.split()).casefold(),
        round(record.price, 2),
        round(record.weight, 2),
    )


def samples() -> list[ProductRecord]:
    """Create product records where four records are repeated with new spellings."""
    rows = [
        ProductRecord("Aurora Desk Lamp", "Lighting", 42.0, 1.8, 0),
        ProductRecord("Breeze Fan 12in", "Cooling", 41.5, 1.9, 1),
        ProductRecord("Cedar Shelf 80cm", "Storage", 65.0, 7.1, 0),
        ProductRecord("Delta Mug 350ml", "Kitchen", 64.0, 7.0, 1),
        ProductRecord("Echo Speaker Mini", "Audio", 59.0, 1.1, 0),
        ProductRecord("Forest Chair Oak", "Furniture", 58.5, 1.2, 1),
        ProductRecord("Glide Keyboard", "Office", 75.0, 0.9, 0),
        ProductRecord("Harbor Towel Set", "Bath", 74.5, 1.0, 1),
        ProductRecord("Iris Planter", "Garden", 18.0, 1.3, 0),
        ProductRecord("Juno Clock Wall", "Decor", 18.5, 1.4, 1),
        ProductRecord("Kite Backpack", "Travel", 88.0, 1.6, 0),
        ProductRecord("Lumen Strip 2m", "Lighting", 88.5, 1.7, 1),
    ]
    duplicates = [
        ProductRecord("aurora  desk lamp", "LIGHTING", 42.0, 1.8, 0),
        ProductRecord("Breeze fan 12IN", "cooling", 41.5, 1.9, 1),
        ProductRecord(" delta mug 350ml ", " Kitchen ", 64.0, 7.0, 1),
        ProductRecord("Echo  Speaker Mini", "Audio", 59.0, 1.1, 0),
    ]
    return rows + duplicates


def random_row_split(
    rows: list[ProductRecord],
) -> tuple[list[ProductRecord], list[ProductRecord]]:
    """Incorrectly split the rows, so duplicates can land on both sides."""
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(rows))
    midpoint = len(rows) // 2

    train = [rows[i] for i in indices[:midpoint]]
    test = [rows[i] for i in indices[midpoint:]]
    return train, test


def dedupe_then_split(
    rows: list[ProductRecord],
) -> tuple[list[ProductRecord], list[ProductRecord]]:
    """Split the canonical records, then keep every copy of a record on one side."""
    grouped: dict[tuple[str, str, float, float], ProductRecord] = {}

    for row in rows:
        grouped.setdefault(canonical(row), row)

    keys = sorted(grouped)
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(keys))
    midpoint = len(keys) // 2
    train_keys = {keys[i] for i in shuffled[:midpoint]}

    train = [row for row in rows if canonical(row) in train_keys]
    test = [row for row in rows if canonical(row) not in train_keys]
    return train, test


def shared_records(
    train: list[ProductRecord],
    test: list[ProductRecord],
) -> set[tuple[str, str, float, float]]:
    """Return canonical records occurring in both train and test."""
    return {canonical(row) for row in train} & {canonical(row) for row in test}


def require_separate_records(
    train: list[ProductRecord],
    test: list[ProductRecord],
) -> None:
    """Require no canonical record to appear in both splits."""
    shared = shared_records(train, test)

    if shared:
        names = ", ".join(sorted({key[0] for key in shared}))
        raise ValueError(
            "Evaluation on unseen records requires each canonical record on "
            f"one side of the split only; shared after normalising case and "
            f"whitespace: {names}."
        )


def nearest_label(train: list[ProductRecord], record: ProductRecord) -> int:
    """Predict the label of the nearest training record."""
    nearest = min(
        train,
        key=lambda row: (row.price - record.price) ** 2 + (row.weight - record.weight) ** 2,
    )
    return nearest.label


def accuracy(train: list[ProductRecord], rows: list[ProductRecord]) -> float | None:
    """Return nearest-neighbour accuracy on the given rows, or None when empty."""
    if not rows:
        return None
    correct = sum(nearest_label(train, row) == row.label for row in rows)
    return round(correct / len(rows), 2)


def measure(approach: str, train: list[ProductRecord], test: list[ProductRecord]) -> dict:
    """Measure the leakage and the model score for one split."""
    shared = shared_records(train, test)
    duplicated = [row for row in test if canonical(row) in shared]
    unseen = [row for row in test if canonical(row) not in shared]
    duplicated_score = accuracy(train, duplicated)

    return {
        "approach": approach,
        "train_rows": len(train),
        "test_rows": len(test),
        "shared_records": len(shared),
        "affected_test_rows": len(duplicated),
        "accuracy_duplicated": "n/a" if duplicated_score is None else duplicated_score,
        "accuracy_new": accuracy(train, unseen),
    }


def run() -> dict:
    """Compare a plain row split with a deduplicated split."""
    rows = samples()
    measurements = []

    for approach, split in [
        ("bad", random_row_split),
        ("fixed", dedupe_then_split),
    ]:
        measurements.append(measure(approach, *split(rows)))

    return {
        "case": "duplicate-records-split",
        "question": (
            "Does this evaluation measure performance on records that do not "
            "appear in training, when exact duplicates cross the split?"
        ),
        "measurements": measurements,
        "requirement": (
            "Each canonical record, after normalising case and whitespace, must "
            "appear on one side of the split only when evaluating unseen records."
        ),
        "interpretation": (
            "A plain row split can place the same record, spelled differently, in "
            "both splits. A nearest-neighbour model then returns the stored "
            "training label for those test rows, so the score mixes memorised "
            "records with genuinely new ones. Grouping the canonical records "
            "before splitting keeps every copy on one side."
        ),
        "limitation": (
            "This toy fixture demonstrates one split requirement. It does not "
            "show that duplicates always inflate a score, and it does not replace "
            "a check of the real data. Duplicates can be expected and harmless "
            "when repeated measurements are separate events in the task."
        ),
    }


def verify(approach: str) -> None:
    """Verify the selected split against the declared requirement."""
    split = random_row_split if approach == "bad" else dedupe_then_split
    require_separate_records(*split(samples()))
