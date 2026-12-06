import numpy as np
import pandas as pd

from src.multitrial.pmlb_policy_replication import partitions


def test_duplicate_features_stay_together_across_train_validation_and_test():
    x = pd.DataFrame({"x": np.repeat(np.arange(80), 2)})
    y = np.repeat(np.arange(80) % 2, 2)
    splits = partitions(x, y)
    assert len(splits) == 3
    heldout = set()
    for train, validation, test in splits:
        train_group, validation_group, test_group = (set(x.iloc[idx]["x"]) for idx in (train, validation, test))
        assert train_group.isdisjoint(validation_group | test_group)
        assert validation_group.isdisjoint(test_group)
        assert heldout.isdisjoint(test)
        heldout.update(test)
