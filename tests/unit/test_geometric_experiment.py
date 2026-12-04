import pytest

from backend.experiments.trajectory_flow.geometric_experiment import _retained_counts


@pytest.fixture
def receipt():
    quotas = {"absent:nominal": 2000, "nonblocking:nominal": 2000,
              "blocking:left": 3000, "blocking:right": 3000}
    retained = {**quotas, "blocking:left": 1229, "blocking:right": 1243}
    return {"count": 10000, "quotas": quotas, "retained_by_group": retained,
            "shortfall_by_group": {key: quotas[key] - n for key, n in retained.items()},
            "status": "insufficient_bank"}


def test_incomplete_bank_requires_explicit_opt_in(receipt):
    with pytest.raises(ValueError, match="--allow-incomplete-bank"):
        _retained_counts(receipt, allow_incomplete_bank=False)
    assert sum(_retained_counts(receipt, allow_incomplete_bank=True).values()) == 6472


@pytest.mark.parametrize("allow", [False, True])
def test_complete_bank_remains_accepted(receipt, allow):
    receipt["retained_by_group"] = receipt["quotas"].copy()
    receipt["shortfall_by_group"] = dict.fromkeys(receipt["quotas"], 0)
    receipt["status"] = "complete"
    assert sum(_retained_counts(receipt, allow_incomplete_bank=allow).values()) == 10000


@pytest.mark.parametrize("n", [0, -1, 3001, 1.5, True])
def test_incomplete_bank_rejects_invalid_group_size(receipt, n):
    receipt["retained_by_group"]["blocking:left"] = n
    receipt["shortfall_by_group"]["blocking:left"] = 3000 - n
    with pytest.raises(ValueError, match="Invalid retained bank"):
        _retained_counts(receipt, allow_incomplete_bank=True)


def test_incomplete_bank_rejects_missing_group(receipt):
    del receipt["retained_by_group"]["blocking:left"]
    with pytest.raises(ValueError, match="Invalid retained bank"):
        _retained_counts(receipt, allow_incomplete_bank=True)


def test_incomplete_bank_rejects_inconsistent_shortfall(receipt):
    receipt["shortfall_by_group"]["blocking:left"] = 0
    with pytest.raises(ValueError, match="Invalid retained bank"):
        _retained_counts(receipt, allow_incomplete_bank=True)


@pytest.mark.parametrize("status", ["complete", "failed"])
def test_opt_in_does_not_accept_inconsistent_status(receipt, status):
    receipt["status"] = status
    with pytest.raises(ValueError, match="Bank status differs"):
        _retained_counts(receipt, allow_incomplete_bank=True)


def test_opt_in_does_not_accept_changed_quotas(receipt):
    receipt["quotas"]["blocking:left"] = 1229
    with pytest.raises(ValueError, match="Invalid retained bank"):
        _retained_counts(receipt, allow_incomplete_bank=True)
