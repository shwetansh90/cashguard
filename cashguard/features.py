"""Turns a stream of transactions into numbers a model can read.

The important rule: when a payment arrives at 14:05, its features may only use what
happened before 14:05. `FeatureStore` enforces that by reading the stream once, in order.
Training and the live API both use this same class, so they can never drift apart.
"""

from collections import defaultdict, deque

import numpy as np

HOUR, DAY = 60, 24 * 60

NAMES = [
    "amount", "senders_1h", "received_1h", "senders_24h", "received_24h", "new_sender_share",
    "sent_out_share_24h", "account_age", "received_vs_balance", "times_usual_income",
    "accounts_on_device", "cash_out_24h", "hour",
]


class FeatureStore:
    def __init__(self, accounts):
        self.accounts = accounts                        # id -> account row
        self.credits = defaultdict(deque)               # last 24h of money in:  (minute, sender, amount)
        self.debits = defaultdict(deque)                # last 24h of money out: (minute, amount, is_cash)
        self.known_senders = defaultdict(set)           # everyone who ever paid this account
        self.lifetime_in = defaultdict(float)
        self.on_device = defaultdict(set)               # device -> accounts seen using it so far

    def add(self, txn):
        """Feed one transaction. Returns features for the receiver, or None for cash withdrawals."""
        now, sender, receiver, amount = txn["minute"], txn["sender"], txn["receiver"], txn["amount"]
        self.on_device[txn["device"]].add(sender)
        self._push(self.debits[sender], (now, amount, receiver is None), now)
        if receiver is None:
            return None

        first_time = sender not in self.known_senders[receiver]
        # "New" is stored with the credit, so it stays true to that moment.
        self._push(self.credits[receiver], (now, sender, amount, first_time), now)
        row = self._features(receiver, now, amount)
        self.known_senders[receiver].add(sender)
        self.lifetime_in[receiver] += amount
        return row

    @staticmethod
    def _push(window, item, now):
        window.append(item)
        while window and now - window[0][0] > DAY:
            window.popleft()

    def _features(self, account_id, now, amount):
        account = self.accounts[account_id]
        credits = self.credits[account_id]
        debits = [d for d in self.debits[account_id] if now - d[0] <= DAY]
        hour = [c for c in credits if now - c[0] <= HOUR]
        in_24h = sum(c[2] for c in credits)
        # A device becomes "shared" when the accounts registered to it have both been active.
        device = self.on_device[account["device"]] | {account_id}
        days = max(1.0, now / DAY)
        usual = self.lifetime_in[account_id] / days
        return np.array([
            amount,
            len({c[1] for c in hour}),
            sum(c[2] for c in hour),
            len({c[1] for c in credits}),
            in_24h,
            sum(c[3] for c in credits) / len(credits),
            sum(d[1] for d in debits) / in_24h,
            account["age_days"],
            in_24h / (account["balance"] + 1),
            min(in_24h / (usual + 100), 500),
            len(device),
            sum(d[2] for d in debits),
            now % DAY // 60,
        ], dtype=float)


def reasons(row, typical):
    """Plain-English reasons, strongest first, comparing this account with ordinary ones.

    `typical` is the 95th percentile of each feature among innocent accounts in training.
    """
    v, t = dict(zip(NAMES, row)), dict(zip(NAMES, typical))
    out = []
    if v["senders_1h"] > max(3, t["senders_1h"]):
        out.append((v["senders_1h"] / t["senders_1h"], f"{v['senders_1h']:.0f} different people paid in within an hour"))
    if v["received_vs_balance"] > t["received_vs_balance"]:
        out.append((v["received_vs_balance"] / t["received_vs_balance"], f"Received {v['received_vs_balance']:.0f}x its usual balance in a day"))
    if v["account_age"] < 90:
        out.append((90 / (v["account_age"] + 1), f"Account is only {v['account_age']:.0f} days old"))
    if v["accounts_on_device"] > 1:
        out.append((v["accounts_on_device"], f"{v['accounts_on_device']:.0f} accounts use the same phone"))
    if v["new_sender_share"] > 0.9 and v["senders_24h"] >= 3:
        out.append((1.5, "Almost nobody paying in has paid this account before"))
    if v["times_usual_income"] > t["times_usual_income"]:
        out.append((1.2, "Far more money than this account normally receives"))
    return [text for _, text in sorted(out, reverse=True)][:4]
