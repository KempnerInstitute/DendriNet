"""Check the mechanisms and pairing used by the local-learning paper examples."""

import runpy
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.requires_git_checkout

SCRIPTS = Path(__file__).resolve().parents[1] / "projects/local_learning/analysis"


def test_branch_delivery_distinguishes_cue_and_parent_slope():
    demo = runpy.run_path(str(SCRIPTS / "branch_delivery.py"))
    signals = demo["terminal_signals"](
        demo["example_tree"](), *demo["example_inputs"]()
    )
    assert signals["autograd"].shape == (3, 16 * 8)
    torch.testing.assert_close(
        signals["full_path"], signals["autograd"], rtol=1e-12, atol=1e-14
    )
    h = signals["resistance"][:, 0]
    assert h[0] == h[1] == 1
    assert 0 < h[2] < h[0]
    assert (
        abs((signals["parent_slope"][0, 0] - signals["parent_slope"][1, 0]).item())
        > 1e-6
    )
    assert torch.all(signals["resistance_times_slope"] <= signals["resistance"])


def test_probe_dictionaries_change_parent_membership_only():
    replay = runpy.run_path(str(SCRIPTS / "replay.py"))
    for rule in replay["PROBE_RULES"]:
        basis = replay["probe_basis"](rule)
        assert basis.shape == (128, 64)
        assert torch.all(basis.count_nonzero(dim=0) == 2)
        assert torch.all(basis.count_nonzero(dim=1) == 1)
        torch.testing.assert_close(basis.T @ basis, torch.eye(64, dtype=basis.dtype))
        left, right = basis.T.nonzero()[:, 1].reshape(-1, 2).T
        assert torch.all(left // 8 == right // 8)
        assert torch.all((left // 2 == right // 2) == (rule == "subtree"))


def test_probe_summary_pairs_by_seed_and_detects_duplicates():
    replay = runpy.run_path(str(SCRIPTS / "replay.py"))
    rows = [
        {
            "seed": seed,
            "rule": rule,
            "draws": draws,
            "policy": "selected",
            "test_nmse": (seed + 1) * (2 if rule == "cross_subtree" else 1),
        }
        for rule in replay["PROBE_RULES"]
        for draws in replay["DRAWS"]
        for seed in range(20)
    ]
    for summary in replay["probe_contrasts"](reversed(rows)).values():
        assert summary["cross_over_sibling"] == pytest.approx(2)
        assert summary["ci_low"] == pytest.approx(2)
        assert summary["ci_high"] == pytest.approx(2)
        assert summary["lower_sibling"] == 20
    with pytest.raises(ValueError, match="twenty seeds"):
        replay["probe_contrasts"](rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        replay["probe_contrasts"]([*rows, rows[0]])
