import pandas as pd

from src.multitrial.ucr_policy_replication import summarize_ucr


def test_primary_endpoint_uses_tasks_and_groups_source_variants():
    rows = []
    for name, margin in (("GunPoint", 0.02), ("GunPointAgeSpan", 0.005)):
        for fold in range(3):
            for family, config, default, validation, test in (
                ("a", "a0", True, 0.8, 0.6 + margin),
                ("a", "a1", False, 0.9, 0.6),
                ("b", "b0", True, 0.4, 0.4),
                ("b", "b1", False, 0.7, 0.3),
            ):
                rows.append(dict(dataset=name, split=fold, family=family, candidate=config,
                                 default=default, validation=validation, test=test))
    summary, decisions = summarize_ucr(pd.DataFrame(rows))
    assert summary["datasets"] == summary["clears"] == 2
    assert summary["source_groups"] == 1
    assert summary["reversals"] == decisions["reversal"].sum() == 1
    assert summary["any_loss_reversals"] == 2
