"""Trains the mule detector and measures it the way a bank would care about.

    python -m cashguard.train              train on one simulated bank, save the model
    python -m cashguard.train --banks 5    repeat on 5 different banks to see how much results move

The split is by time: learn from days 0-23, choose settings on days 24-31, and report
days 32-44 once. A random split would let the model peek at the future.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer

from .features import DAY, NAMES, FeatureStore
from .hideouts import Hideouts
from .world import DAYS, DB, World

ROOT = Path(__file__).resolve().parent.parent
MODEL, REPORT = ROOT / "data" / "model.joblib", ROOT / "reports" / "metrics.json"
TRAIN_END, VAL_END = 24 * DAY, 32 * DAY
# How many innocent accounts a day the fraud team can afford to check for nothing.
FALSE_ALARMS_PER_DAY = 5
# Picked from the five-bank comparison (--banks 5), not from this bank's own test days:
# it stopped the most rings on average, and its worst bank was no worse than the forest's.
CHOSEN = "gradient boosting"


def read(path=DB):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    accounts = {r["id"]: dict(r) for r in db.execute("SELECT * FROM accounts")}
    txns = [dict(r) for r in db.execute("SELECT * FROM txns ORDER BY minute, id")]
    rings = [dict(r) for r in db.execute("SELECT * FROM rings")]
    db.close()
    return accounts, txns, rings


def is_mule(accounts, account_id, minute):
    """True while the account is being used. A rented account goes back to normal afterwards."""
    row = accounts[account_id]
    return row["mule_since"] is not None and row["mule_since"] <= minute <= row["mule_until"]


def build_table(accounts, txns):
    """One row per payment received. The label: was the receiver working as a mule by then?"""
    store, rows, meta = FeatureStore(accounts), [], []
    for t in txns:
        row = store.add(t)
        if row is not None:
            rows.append(row)
            meta.append((t["minute"], t["receiver"], is_mule(accounts, t["receiver"], t["minute"])))
    minute, account, label = zip(*meta)
    return np.array(rows), np.array(minute), np.array(account), np.array(label)


class ThreeStrikes:
    """The simple rule a bank might start with. Any model has to beat this to be worth having."""

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        col = {n: X[:, i] for i, n in enumerate(NAMES)}
        score = ((col["senders_1h"] >= 3).astype(float) + (col["account_age"] < 90)
                 + (col["received_vs_balance"] > 3) + col["amount"] / 1e7)
        return np.column_stack([1 - score / 4, score / 4])


def candidates(seed):
    return {
        "three-strikes rule": ThreeStrikes(),
        "logistic regression": make_pipeline(PowerTransformer(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=4, random_state=seed),
        "gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, min_samples_leaf=30, random_state=seed),
    }


def first_alerts(minute, account, score, threshold):
    """The first time each account crosses the line. One account is one alert, not fifty."""
    first = {}
    for i in np.flatnonzero(score >= threshold):
        first.setdefault(account[i], minute[i])
    return first


def pick_threshold(minute, account, label, score, days):
    """Lowest threshold that keeps false alarms within the budget, chosen on validation days."""
    best = {}
    for s, a, bad in zip(score, account, label):
        if not bad:
            best[a] = max(best.get(a, 0), s)
    worst = sorted(best.values(), reverse=True)
    allowed = int(FALSE_ALARMS_PER_DAY * days)
    return float(np.nextafter(worst[allowed], 2))


def judge(rings, alerts, accounts, days):
    """Score alerts on rings, because that is what matters: was the cash still there?"""
    warning, saved, total = [], 0, 0
    for r in rings:
        times = [alerts[m] for m in (r["first_mule"], r["exit_mule"]) if m in alerts and alerts[m] >= r["start"]]
        total += r["total"]
        if times and min(times) < r["cashout"]:
            warning.append(r["cashout"] - min(times))
            saved += r["total"]
    return {
        "rings": len(rings),
        "stopped_in_time": len(warning),
        "stopped_share": len(warning) / len(rings),
        "money_in_reach_share": saved / total,
        "median_warning_min": float(np.median(warning)) if warning else 0.0,
        "false_alarms_per_day": sum(not is_mule(accounts, a, m) for a, m in alerts.items()) / days,
    }


def evaluate_places(accounts, txns, alerts_all, rings):
    """Where will the cash come out? Compare our guess with always naming the busiest zone."""
    by_account = {}
    for r in rings:
        by_account[r["first_mule"]] = by_account[r["exit_mule"]] = r
    hideouts, hits, seen = Hideouts(accounts), Counter(), set()
    pending = sorted((m, a) for a, m in alerts_all.items())
    i = 0
    for t in txns:
        while i < len(pending) and pending[i][0] < t["minute"]:
            minute, account = pending[i]
            i += 1
            ring = by_account.get(account)
            hideouts.flag(account)
            if ring and minute >= VAL_END and minute < ring["cashout"] and ring["id"] not in seen:
                seen.add(ring["id"])
                hits["asked"] += 1
                ranked = [z for z, _ in hideouts.guess(account)]
                hits["top1"] += ring["zone"] == ranked[0]
                hits["top3"] += ring["zone"] in ranked[:3]
                hits["busiest"] += ring["zone"] in hideouts.busiest()[:3]
                if any(hideouts.cash[a] for a in hideouts.connected(account)):
                    hits["linked"] += 1
                    hits["linked_top3"] += ring["zone"] in ranked[:3]
        hideouts.add(t)
    n = hits["asked"]
    return {"alerts": n, "top1": hits["top1"] / n, "top3": hits["top3"] / n, "busiest_zones_top3": hits["busiest"] / n,
            "linked_alerts": hits["linked"], "linked_top3": hits["linked_top3"] / max(1, hits["linked"])}


def run(seed, path=DB, save=False):
    if save and path.exists():
        accounts, txns, rings = read(path)
    else:
        w = World(seed=seed).build()
        accounts = {a["id"]: a for a in w.accounts}
        keys = ("minute", "sender", "receiver", "amount", "channel", "device", "zone")
        txns, rings = [dict(zip(keys, t)) for t in w.txns], w.rings

    X, minute, account, y = build_table(accounts, txns)
    train, val, test = minute < TRAIN_END, (minute >= TRAIN_END) & (minute < VAL_END), minute >= VAL_END
    # A ring belongs to a period only if all of it happened there.
    val_rings = [r for r in rings if TRAIN_END <= r["start"] and r["cashout"] < VAL_END]
    test_rings = [r for r in rings if r["start"] >= VAL_END]
    val_days, test_days = (VAL_END - TRAIN_END) / DAY, DAYS - VAL_END / DAY

    results, fitted = {}, {}
    for name, model in candidates(seed).items():
        model.fit(X[train], y[train])
        val_score, test_score = model.predict_proba(X[val])[:, 1], model.predict_proba(X[test])[:, 1]
        threshold = pick_threshold(minute[val], account[val], y[val], val_score, val_days)
        fitted[name] = (model, threshold)
        results[name] = {
            "average_precision": float(average_precision_score(y[test], test_score)),
            "validation": judge(val_rings, first_alerts(minute[val], account[val], val_score, threshold), accounts, val_days),
            "test": judge(test_rings, first_alerts(minute[test], account[test], test_score, threshold), accounts, test_days),
        }

    chosen = CHOSEN
    model, threshold = fitted[chosen]
    # Places are judged on alerts from every period, but scored only on test days.
    later = minute >= TRAIN_END
    alerts = first_alerts(minute[later], account[later], model.predict_proba(X[later])[:, 1], threshold)
    places = evaluate_places(accounts, txns, alerts, rings)

    hard = {
        "slow rings": [r for r in test_rings if r["slow"]],
        "rented account with a normal past": [r for r in test_rings if accounts[r["first_mule"]]["kind"] == "person"],
        "three victims or fewer": [r for r in test_rings if r["victims"] <= 3],
    }
    test_alerts = {a: m for a, m in alerts.items() if m >= VAL_END}
    weak = {k: judge(v, test_alerts, accounts, test_days) for k, v in hard.items() if v}
    report = {"seed": seed, "chosen": chosen, "threshold": threshold, "payments_scored": int(test.sum()),
              "mule_share": float(y[test].mean()), "models": results, "places": places, "hard_cases": weak}

    if save:
        typical = np.percentile(X[train & ~y], 95, axis=0)
        delays = [r["cashout"] - m for r in rings if r["cashout"] < VAL_END
                  for m in [min((alerts.get(a, np.inf) for a in (r["first_mule"], r["exit_mule"])))] if m < r["cashout"]]
        MODEL.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "threshold": threshold, "typical": typical, "name": chosen,
                     "delay": np.percentile(delays, [10, 50, 90]).tolist()}, MODEL)
    return report


def show(report):
    print(f"\nTest period: {report['payments_scored']:,} payments, {report['mule_share']:.1%} of them to mules")
    print(f"{'model':<22}{'avg precision':>14}{'rings stopped':>15}{'warning':>10}{'false alarms/day':>18}")
    for name, r in report["models"].items():
        t = r["test"]
        star = " *" if name == report["chosen"] else ""
        print(f"{name + star:<22}{r['average_precision']:>14.3f}{t['stopped_in_time']:>8}/{t['rings']} {t['stopped_share']:>4.0%}"
              f"{t['median_warning_min']:>6.0f} min{t['false_alarms_per_day']:>18.1f}")
    p = report["places"]
    print(f"\nCash-out place: right zone first {p['top1']:.0%}, within three guesses {p['top3']:.0%} (busiest zones alone: {p['busiest_zones_top3']:.0%})")
    print(f"  when the account is linked to an earlier case ({p['linked_alerts']} of {p['alerts']}): {p['linked_top3']:.0%} within three guesses")
    for name, r in report["hard_cases"].items():
        print(f"  {name}: {r['stopped_in_time']}/{r['rings']} stopped in time")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--banks", type=int, default=1)
    banks = args.parse_args().banks
    REPORT.parent.mkdir(exist_ok=True)
    if banks == 1:
        if not DB.exists():
            World().build().save()
        report = run(World.seed, save=True)
        show(report)
        REPORT.write_text(json.dumps(report, indent=1))
    else:
        rows = defaultdict(list)
        for seed in range(100, 100 + banks):
            report = run(seed)
            show(report)
            for name, r in report["models"].items():
                rows[name].append([r["test"]["stopped_share"], r["test"]["false_alarms_per_day"], r["average_precision"]])
        spread = {n: {"stopped_share": [min(c := [r[0] for r in v]), float(np.mean(c)), max(c)],
                      "false_alarms_per_day": float(np.mean([r[1] for r in v])),
                      "average_precision": float(np.mean([r[2] for r in v]))} for n, v in rows.items()}
        (REPORT.parent / "other_banks.json").write_text(json.dumps(spread, indent=1))
        print("\nAcross banks (worst / mean / best share of rings stopped):")
        for n, s in spread.items():
            print(f"  {n:<22}" + " / ".join(f"{x:.0%}" for x in s["stopped_share"]) + f"   {s['false_alarms_per_day']:.1f} false alarms a day")
