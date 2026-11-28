"""The new program admits only the scheduled wave and keeps partial costs."""

import pytest

from cap_harness.artifacts import atomic_json
from geoevo import decision_window_program as program
from geoevo import open_budget


def test_journal_precedes_launch_and_unfinished_a_blocks_only_a(tmp_path):
    root = tmp_path / "program"
    program.initialize(root)
    first = root / "a" / "first"
    next_a = root / "a" / "next"
    first_b = root / "b" / "first"

    def simulate_partial(case):
        assert open_budget.registered(root, case)
        atomic_json(case / "39101/run-a/run.json", {"status": "in_progress"})
        return {}

    with pytest.raises(ValueError, match="one registered slot"):
        program.run_admitted(root, "a_confirmation", [first, next_a], simulate_partial)
    program.run_admitted(root, "a_confirmation", [first], simulate_partial)
    with pytest.raises(ValueError, match="partial evidence"):
        program.run_admitted(root, "a_confirmation", [next_a], simulate_partial)

    def simulate_terminal(case):
        assert open_budget.registered(root, case)
        receipt = {"case_id": case.name, "run_id": "run-b", "steps_executed": 11}
        atomic_json(case / "39201/run-b/outcome.json", receipt)
        atomic_json(case / "receipt.json", receipt)
        return receipt

    program.run_admitted(root, "b_screen", [first_b], simulate_terminal)
    report = open_budget.inspect(root)
    assert report["physical_launches"] == 2
    assert report["unresolved_attempts"] == 1
    assert report["observed_cost"]["steps_executed"] == 11
    assert [row["allocation"] for row in program.receipt_index(root, report)] == [
        "a_confirmation", "b_screen",
    ]
