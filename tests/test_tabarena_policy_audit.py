import pandas as pd

from src.multitrial.tabarena_policy_audit import normalize, summarize_tasks


def test_relative_material_loss_uses_task_mean_and_strict_majority():
    rows = pd.DataFrame({
        "dataset": ["clear"] * 3 + ["tie"] * 3,
        "winner_test": [-0.21, -0.20, -0.20, -0.21, -0.20, -0.20],
        "test_median": [-0.30, -0.30, -0.20, -0.30, -0.20, -0.20],
        "default_policy_test": [-0.20] * 6,
    })
    rows["total_gain"] = rows["winner_test"] - rows["default_policy_test"]
    result, per_task = summarize_tasks(rows)
    assert result["rank_clears"] == result["material_reversals"] == 1
    assert per_task.set_index("dataset").loc["clear", "reversal"]
    assert normalize("coil2000_insurance_policies") == normalize("coil2000")
