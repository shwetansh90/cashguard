"""Guesses where the cash will come out.

Crews reuse phones and send money between their own accounts. So when an account is flagged,
we look at accounts connected to it (same phone, or a direct transfer between two suspicious
accounts) and ask where *they* withdrew cash before. With no connections, fall back to the
zones where flagged accounts usually withdraw.
"""

from collections import Counter, defaultdict

import networkx as nx

from .world import ZONES


class Hideouts:
    def __init__(self, accounts):
        self.accounts = accounts
        self.flagged = set()
        self.links = nx.Graph()
        self.cash = defaultdict(Counter)      # account -> zones it withdrew in, all past
        for account in accounts.values():
            self.links.add_node(account["id"])
        self.seen_on = defaultdict(set)       # device -> accounts already active on it

    def add(self, txn):
        self.seen_on[txn["device"]].add(txn["sender"])
        if txn["receiver"] is None:
            self.cash[txn["sender"]][txn["zone"]] += 1
        elif txn["channel"] == "IMPS":
            self.links.add_edge(txn["sender"], txn["receiver"], why="transfer")

    def flag(self, account_id):
        self.flagged.add(account_id)

    def connected(self, account_id, reach=2):
        """Flagged accounts within two steps, moving by shared phone or bulk transfer."""
        found, edge = {account_id}, {account_id}
        for _ in range(reach):
            step = set()
            for a in edge:
                step |= self.seen_on[self.accounts[a]["device"]]
                step |= {b for b in self.links.neighbors(a) if b in self.flagged}
            edge = step - found
            found |= edge
        return found - {account_id}

    def busiest(self):
        """Zones ordered by past withdrawals from flagged accounts."""
        total = Counter()
        for a in self.flagged:
            total.update(self.cash[a])
        return sorted(range(len(ZONES)), key=lambda z: -total[z])

    def guess(self, account_id):
        """Zones with a share each, most likely first. Shares are vote counts, not calibrated odds."""
        votes = Counter()
        for friend in self.connected(account_id):
            if self.cash[friend]:
                votes[self.cash[friend].most_common(1)[0][0]] += 3
        for a in self.flagged:                 # a gentle pull towards zones busy with fraud
            for zone, n in self.cash[a].items():
                votes[zone] += n / 200
        for zone in range(len(ZONES)):
            votes[zone] += 0.05
        total = sum(votes.values())
        return [(z, n / total) for z, n in votes.most_common()]
