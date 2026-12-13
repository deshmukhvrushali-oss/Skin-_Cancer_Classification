import pandas as pd
import pytest

from dataset import CLASS_NAMES, stratified_splits


def test_stratified_split_keeps_all_rows():
    rows = []
    for label in range(len(CLASS_NAMES)):
        rows.extend([{"label": label, "image_id": f"{label}_{i}"} for i in range(20)])
    train, validation, test = stratified_splits(pd.DataFrame(rows), seed=7)
    assert len(train) + len(validation) + len(test) == len(rows)
    assert set(train.label) == set(range(len(CLASS_NAMES)))
    assert set(validation.label) == set(range(len(CLASS_NAMES)))
    assert set(test.label) == set(range(len(CLASS_NAMES)))


def test_split_rejects_too_small_class():
    frame = pd.DataFrame({"label": [0, 0, 1, 1, 1]})
    with pytest.raises(ValueError):
        stratified_splits(frame)
