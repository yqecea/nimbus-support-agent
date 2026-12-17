from __future__ import annotations

from datetime import date

from nimbus.db import init_db, list_refunds, lookup_account, record_refund, refund_eligibility


def test_init_db_seeds_accounts(tmp_path):
    path = init_db(tmp_path / "nimbus.sqlite")
    acc = lookup_account(path, "ACC-1042")
    assert acc["plan"] == "Team"
    assert acc["seats"] == 12
    assert lookup_account(path, "ACC-0000") is None


def test_init_db_force_reseeds(tmp_path):
    path = tmp_path / "nimbus.sqlite"
    init_db(path, force=True)
    record_refund(path, "ACC-3310", 16.0, "test", approved_by="test", as_of=date(2026, 12, 17))
    assert len(list_refunds(path, "ACC-3310")) == 1
    init_db(path, force=True)
    assert len(list_refunds(path, "ACC-3310")) == 0


def test_refund_eligibility_window():
    acc_3310 = {
        "last_payment_date": "2026-12-15",
        "last_payment_amount": 16.0,
        "refunds_issued": 0,
    }
    result = refund_eligibility(acc_3310, date(2026, 12, 17))
    assert result["eligible"] is True
    assert result["amount"] == 16.0

    acc_3140 = {
        "last_payment_date": "2026-12-01",
        "last_payment_amount": 24.0,
        "refunds_issued": 0,
    }
    result = refund_eligibility(acc_3140, date(2026, 12, 17))
    assert result["eligible"] is False
    assert "14 days" in result["reason"]


def test_refund_eligibility_no_payment_and_too_many_refunds():
    free = {"last_payment_date": None, "last_payment_amount": None, "refunds_issued": 0}
    assert refund_eligibility(free, date(2026, 12, 17))["eligible"] is False

    many = {"last_payment_date": "2026-12-15", "last_payment_amount": 10.0, "refunds_issued": 3}
    assert refund_eligibility(many, date(2026, 12, 17))["eligible"] is False


def test_record_refund_inserts_and_increments(tmp_path):
    path = init_db(tmp_path / "nimbus.sqlite")
    before = lookup_account(path, "ACC-3310")["refunds_issued"]
    refund_id = record_refund(
        path, "ACC-3310", 16.0, "no longer needed", approved_by="tester", as_of=date(2026, 12, 17)
    )
    assert refund_id.startswith("RF-")
    rows = list_refunds(path, "ACC-3310")
    assert len(rows) == 1
    assert rows[0]["amount"] == 16.0
    assert lookup_account(path, "ACC-3310")["refunds_issued"] == before + 1
