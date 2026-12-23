import json

import numpy as np
import pytest

from cashguard import investigator
from cashguard.features import DAY, NAMES, FeatureStore
from cashguard.hideouts import Hideouts
from cashguard.train import first_alerts, judge, pick_threshold
from cashguard.world import World


def account(id, device="D1", age=400, balance=1000, **extra):
    return {"id": id, "device": device, "age_days": age, "balance": balance, "mule_since": None, "mule_until": None, **extra}


def txn(minute, sender, receiver, amount=100, device="D1", channel="UPI", zone=0, id=0):
    return {"id": id, "minute": minute, "sender": sender, "receiver": receiver, "amount": amount, "device": device, "channel": channel, "zone": zone}


def feature(row, name):
    return row[NAMES.index(name)]


# ------------------------------------------------------------------ features
def test_features_never_change_when_the_future_does():
    """The big one. Cutting the stream short must not alter any earlier feature."""
    w = World(seed=3, people=150, shops=10, sellers=5, collectors_per_day=2, rings_per_day=2, crews=3).build()
    accounts = {a["id"]: a for a in w.accounts}
    keys = ("minute", "sender", "receiver", "amount", "channel", "device", "zone")
    txns = [dict(zip(keys, t)) for t in w.txns]
    full = [r for r in map(FeatureStore(accounts).add, txns)]
    short = [r for r in map(FeatureStore(accounts).add, txns[: len(txns) // 2])]
    for a, b in zip(full, short):
        assert (a is None and b is None) or np.array_equal(a, b)


def test_counts_people_not_payments():
    store = FeatureStore({x: account(x) for x in "ABC"})
    store.add(txn(0, "A", "C"))
    store.add(txn(5, "A", "C"))
    row = store.add(txn(9, "B", "C"))
    assert feature(row, "senders_1h") == 2
    assert feature(row, "received_1h") == 300


def test_old_payments_fall_out_of_the_window():
    store = FeatureStore({x: account(x) for x in "AB"})
    store.add(txn(0, "A", "B", 9999))
    assert feature(store.add(txn(DAY + 1, "A", "B", 50)), "received_24h") == 50


def test_shared_phone_is_noticed():
    store = FeatureStore({"A": account("A", "X"), "M1": account("M1", "P"), "M2": account("M2", "P")})
    store.add(txn(0, "M1", None, device="P", channel="ATM"))
    assert feature(store.add(txn(5, "A", "M2", device="X")), "accounts_on_device") == 2


# ------------------------------------------------------------------ scoring
RING = {"id": 0, "first_mule": "M", "exit_mule": "M", "start": 0, "cashout": 60, "total": 500}


@pytest.mark.parametrize("alert_at, stopped", [(30, 1), (61, 0)])
def test_an_alert_after_the_cash_is_gone_does_not_count(alert_at, stopped):
    accounts = {"M": account("M", mule_since=0, mule_until=60)}
    assert judge([RING], {"M": alert_at}, accounts, 1)["stopped_in_time"] == stopped


def test_flagging_a_rented_account_before_it_was_rented_is_a_false_alarm():
    accounts = {"M": account("M", mule_since=100, mule_until=160)}
    assert judge([RING], {"M": 50}, accounts, 1)["false_alarms_per_day"] == 1


def test_threshold_respects_the_false_alarm_budget():
    n = 200
    score, minute = np.linspace(0, 1, n), np.arange(n)
    names, label = np.array([f"A{i}" for i in range(n)]), np.zeros(n, bool)
    threshold = pick_threshold(minute, names, label, score, days=2)
    assert len(first_alerts(minute, names, score, threshold)) == 10


# ------------------------------------------------------------------ places
def test_linked_phone_points_to_the_crews_zone():
    h = Hideouts({"M1": account("M1", "P"), "M2": account("M2", "P")})
    h.add(txn(0, "M1", None, device="P", channel="ATM", zone=4))
    h.flag("M2")
    assert h.guess("M2")[0][0] == 4


# ------------------------------------------------------------------ investigator
class TinyBook:
    accounts = {"M": account("M")}
    txns = [txn(1, "A", "M", id=11), txn(2, "B", "M", id=12), txn(99, "M", None, id=13, channel="ATM")]

    def history(self, account_id, until, since=0):
        return [t for t in self.txns if since <= t["minute"] <= until and account_id in (t["sender"], t["receiver"])]


FACTS = {"account": "M", "minute": 50, "txn": 12, "score": 0.9, "reasons": ["Two people paid in"], "place": {}}


def call(name, args):
    return {"tool_calls": [{"id": "c", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_invented_citations_are_caught():
    def model(messages):
        if messages[-1]["role"] != "tool":
            return call("get_transactions", {"account_id": "M"})
        return call("submit_report", {"summary": "s", "decision": "freeze", "findings": [{"claim": "c", "txn_ids": [11, 777]}]})

    finding = investigator.investigate(TinyBook(), FACTS, model)["findings"][0]
    assert finding["real"] == [11] and finding["invented"] == [777]


def test_investigator_cannot_see_past_the_alert():
    shown = investigator.Evidence(TinyBook(), FACTS).run("get_transactions", "M")
    assert [t["id"] for t in shown] == [11, 12]


def test_answer_key_is_never_shown_to_the_model():
    assert "mule" not in json.dumps(investigator.Evidence(TinyBook(), FACTS).run("get_account", "M"))


def test_investigator_gives_up_instead_of_looping():
    with pytest.raises(investigator.InvestigatorError):
        investigator.investigate(TinyBook(), FACTS, lambda messages: {"content": "hmm"})


def test_rule_report_only_cites_real_transactions():
    report = investigator.written_by_rules(TinyBook(), FACTS)
    assert all(f["real"] and not f["invented"] for f in report["findings"])
