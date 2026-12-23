"""Replays the test period and turns each fraud ring into a case you can watch.

Nothing here retrains or looks ahead: every score comes from the saved model reading the
stream in order, on days it never saw in training.
"""

import joblib
import numpy as np

from .features import FeatureStore, reasons
from .hideouts import Hideouts
from .train import MODEL, VAL_END, read
from .world import ZONES


class CaseBook:
    def __init__(self):
        self.accounts, self.txns, rings = read()
        saved = joblib.load(MODEL)
        self.model, self.threshold, self.delay = saved["model"], saved["threshold"], saved["delay"]
        self.typical, self.model_name = saved["typical"], saved["name"]
        self.by_id = {t["id"]: t for t in self.txns}
        self._score_test_period()
        # A few rings are too small to be interesting to watch, so they are left out of the demo only.
        self.rings = {r["id"]: r for r in rings if r["start"] >= VAL_END and r["victims"] >= 4 and not r["slow"]}

    def _score_test_period(self):
        store, rows, ids = FeatureStore(self.accounts), [], []
        for t in self.txns:
            row = store.add(t)
            if row is not None and t["minute"] >= VAL_END:
                rows.append(row)
                ids.append(t["id"])
        rows = np.array(rows)
        scores = self.model.predict_proba(rows)[:, 1]
        self.scored = {i: (float(s), row) for i, s, row in zip(ids, scores, rows)}

    # ------------------------------------------------------------ looking things up
    def history(self, account_id, until, since=0):
        return [t for t in self.txns if since <= t["minute"] <= until and account_id in (t["sender"], t["receiver"])]

    def alert_for(self, account_id, since, until):
        """First payment that pushed this account over the line."""
        for t in self.txns:
            if since <= t["minute"] <= until and t["receiver"] == account_id:
                score, row = self.scored.get(t["id"], (0, None))
                if score >= self.threshold:
                    return {"minute": t["minute"], "txn": t["id"], "score": score, "reasons": reasons(row, self.typical)}
        return None

    def place_guess(self, account_id, minute):
        """Rank zones using only withdrawals made before the alert."""
        hideouts = Hideouts(self.accounts)
        for t in self.txns:
            if t["minute"] >= minute:
                break
            hideouts.add(t)
            if t["receiver"] and self.scored.get(t["id"], (0,))[0] >= self.threshold:
                hideouts.flag(t["receiver"])
        hideouts.flag(account_id)
        linked = [a for a in hideouts.connected(account_id) if hideouts.cash[a]]
        return {"zones": [{"name": ZONES[z], "share": round(p, 3)} for z, p in hideouts.guess(account_id)[:3]], "linked_accounts": linked}

    # ------------------------------------------------------------ one case
    def decoys(self, ring, start, end, count):
        """Innocent accounts that were busy at the same time. The more suspicious they look, the better."""
        guilty = {ring["first_mule"], ring["exit_mule"]}
        best = {}
        for t in self.txns:
            a = t["receiver"]
            if start <= t["minute"] <= end and a and a not in guilty and self.accounts[a]["kind"] in ("person", "seller"):
                if self.accounts[a]["mule_since"] is None:
                    n, top = best.get(a, (0, 0))
                    best[a] = (n + 1, max(top, self.scored[t["id"]][0]))
        ranked = sorted(best, key=lambda a: (-min(best[a][0], 4), -best[a][1]))
        return ranked[:count]

    def case(self, ring_id):
        ring = self.rings[ring_id]
        guilty = list(dict.fromkeys([ring["first_mule"], ring["exit_mule"]]))
        start = ring["start"] - 45
        end = max(t["minute"] for t in self.history(ring["exit_mule"], ring["cashout"] + 300, ring["cashout"])
                  if t["channel"] == "ATM") + 1
        suspects = sorted(guilty + self.decoys(ring, start, end, 6 - len(guilty)))   # sorted by id, so order gives nothing away

        events = []
        for t in self.txns:
            if start <= t["minute"] <= end and (t["sender"] in suspects or t["receiver"] in suspects):
                events.append({"id": t["id"], "at": round(t["minute"] - start, 2), "from": t["sender"], "to": t["receiver"],
                               "amount": t["amount"], "channel": t["channel"],
                               "zone": ZONES[t["zone"]] if t["channel"] == "ATM" else None})
        alerts = []
        for a in suspects:
            hit = self.alert_for(a, start, end)
            if hit:
                alerts.append({"account": a, "at": round(hit["minute"] - start, 2), "txn": hit["txn"],
                               "score": round(hit["score"], 3), "reasons": hit["reasons"]})
        return {
            "id": ring_id, "clock": round(start % 1440, 1), "length": round(end - start, 1),
            "suspects": [{"id": a, "age_days": self.accounts[a]["age_days"], "balance": self.accounts[a]["balance"]} for a in suspects],
            "events": events, "alerts": sorted(alerts, key=lambda a: a["at"]),
            "answer": {"mules": guilty, "first": ring["first_mule"], "exit": ring["exit_mule"], "cashout": round(ring["cashout"] - start, 2),
                       "zone": ZONES[ring["zone"]], "victims": ring["victims"]},
        }

    def facts(self, ring_id, account_id):
        """What an investigator could know about an account at the moment it was flagged."""
        ring = self.rings[ring_id]
        hit = self.alert_for(account_id, ring["start"] - 45, ring["cashout"] + 300)
        if not hit:
            return None
        return {"account": account_id, **hit, "place": self.place_guess(account_id, hit["minute"]),
                "minutes_left": {"fast": round(self.delay[0]), "usual": round(self.delay[1]), "slow": round(self.delay[2])}}
