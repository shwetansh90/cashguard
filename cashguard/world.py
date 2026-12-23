"""A small synthetic bank.

Real fraud data is private, so this file invents a city: people who pay friends and shops,
and crews who move stolen money through mule accounts and take it out at ATMs.

Two choices keep the problem honest:
  * Some innocent accounts look guilty. Trip organisers collect from a dozen friends in an
    hour, new online sellers are paid by strangers all day, and salaries arrive in one big lump.
  * Some guilty accounts look innocent. A third of mules are real people who rent out an
    account they have used normally for years, and some crews work slowly.
  * "Never seen before" proves nothing. Plenty of real people barely use their account, and
    crews warm a new account up with small payments before using it.

Run it with:  python -m cashguard.world
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DB = Path(__file__).resolve().parent.parent / "data" / "bank.db"
DAYS = 45
MINUTES_PER_DAY = 24 * 60

ZONES = [
    "Sector 14, Gurugram", "Nehru Place", "Connaught Place", "Laxmi Nagar", "Sector 18, Noida",
    "Karol Bagh", "Saket", "Dwarka Sector 21", "Rohini Sector 10",
]

# How likely a payment is at each hour of the day, midnight first.
HOURS = np.array([1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 9, 9, 9, 8, 8, 8, 9, 9, 8, 7, 5, 4, 3, 2], float)
HOURS /= HOURS.sum()


@dataclass
class World:
    seed: int = 7
    people: int = 3000
    shops: int = 120
    sellers: int = 90
    collectors_per_day: int = 7
    rings_per_day: int = 8
    crews: int = 14
    accounts: list = field(default_factory=list)
    txns: list = field(default_factory=list)
    rings: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        # IDs are handed out in random order so the number says nothing about the account.
        self._ids = iter(self.rng.permutation(900_000) + 100_000)
        self._devices = 0

    # ---------------------------------------------------------------- helpers
    def account(self, kind, age, balance, zone=None, device=None):
        if device is None:
            self._devices += 1
            device = f"DEV-{self._devices:05d}"
        zone = int(self.rng.integers(len(ZONES))) if zone is None else zone
        acc = {"id": f"ACC-{next(self._ids)}", "kind": kind, "age_days": int(age),
               "balance": float(round(balance)), "zone": zone, "device": device, "mule_since": None, "mule_until": None}
        self.accounts.append(acc)
        return acc

    def pay(self, minute, sender, receiver, amount, channel="UPI", zone=None):
        """Record one transfer. Cash withdrawals have no receiver."""
        self.txns.append((
            float(minute), sender["id"], receiver["id"] if receiver else None, float(round(amount)),
            channel, sender["device"], sender["zone"] if zone is None else zone,
        ))

    def moment(self, day):
        return day * MINUTES_PER_DAY + self.rng.choice(24, p=HOURS) * 60 + self.rng.uniform(0, 60)

    # ---------------------------------------------------------------- ordinary life
    def ordinary_life(self):
        rng = self.rng
        folk = [self.account("person", rng.integers(20, 3500), rng.lognormal(10.2, 0.8)) for _ in range(self.people)]
        shops = [self.account("shop", rng.integers(60, 3000), rng.lognormal(11, 0.7)) for _ in range(self.shops)]
        # Most people are quiet and a few are very busy. Busy people also get paid more often.
        activity = rng.gamma(0.7, 1.6, size=self.people) + 0.01
        friends = [rng.choice(self.people, size=8, replace=False, p=activity / activity.sum()) for _ in folk]

        sellers = [self.account("seller", rng.integers(3, 900), rng.lognormal(9, 0.9)) for _ in range(self.sellers)]
        payday = rng.integers(0, 30, size=self.people)
        employers = [self.account("employer", rng.integers(400, 4000), rng.lognormal(14, 0.5)) for _ in range(40)]

        for day in range(DAYS):
            for seller in sellers:
                self.selling_day(day, seller, folk)
            for i in np.flatnonzero(payday == day % 30):
                self.payday(day, employers[i % 40], folk[i])
            for _ in range(rng.poisson(self.people / 250)):
                self.one_off_sale(day, folk)
            for i, person in enumerate(folk):
                for _ in range(rng.poisson(activity[i])):
                    t, roll = self.moment(day), rng.random()
                    if roll < 0.52:
                        self.pay(t, person, shops[rng.integers(self.shops)], rng.lognormal(5.8, 0.9))
                    elif roll < 0.90:
                        friend = folk[rng.choice(friends[i])]
                        if friend is not person:
                            self.pay(t, person, friend, rng.lognormal(6.8, 1.1))
                    else:
                        self.pay(t, person, None, rng.choice([1000, 2000, 5000, 10000]), "ATM")
            for _ in range(self.collectors_per_day):
                self.collection(day, folk)
        return folk

    def collection(self, day, folk):
        """An innocent person collecting for a trip, rent or a wedding. Looks a lot like a mule."""
        rng = self.rng
        host = folk[rng.integers(len(folk))]
        start, span = self.moment(day), rng.uniform(15, 300)
        total = 0
        share = rng.lognormal(7.9, 0.7)
        for giver in rng.choice(len(folk), size=rng.integers(4, 16), replace=False):
            if folk[giver] is host:
                continue
            amount = share * rng.uniform(0.8, 1.2)
            total += amount
            self.pay(start + rng.uniform(0, span), folk[giver], host, amount)
        later = start + span + rng.uniform(10, 600)
        if rng.random() < 0.45:
            self.withdraw(later, host, total * rng.uniform(0.5, 0.95), host["zone"])
        else:
            self.pay(later, host, folk[rng.integers(len(folk))], total * rng.uniform(0.7, 1.0), "IMPS")

    def selling_day(self, day, seller, folk):
        """A small online seller: strangers pay all day, then stock is bought or cash is taken."""
        rng, total, last = self.rng, 0, 0
        for buyer in rng.choice(len(folk), size=rng.poisson(3.5), replace=False):
            t, amount = self.moment(day), rng.lognormal(7.3, 0.9)
            self.pay(t, folk[buyer], seller, amount)
            total, last = total + amount, max(last, t)
        if total > 2000 and rng.random() < 0.6:
            if rng.random() < 0.35:
                self.withdraw(last + rng.uniform(5, 240), seller, total * rng.uniform(0.5, 0.95), seller["zone"])
            else:
                self.pay(last + rng.uniform(5, 240), seller, folk[rng.integers(len(folk))], total * rng.uniform(0.5, 0.95), "IMPS")

    def payday(self, day, employer, person):
        rng, t = self.rng, day * MINUTES_PER_DAY + self.rng.uniform(9, 13) * 60
        salary = rng.lognormal(10.1, 0.5)
        self.pay(t, employer, person, salary, "IMPS")
        if rng.random() < 0.4:
            self.withdraw(t + rng.uniform(20, 600), person, salary * rng.uniform(0.2, 0.7), person["zone"])

    def one_off_sale(self, day, folk):
        """Somebody sells a bike or a phone to a stranger. One big payment, never seen again."""
        rng = self.rng
        buyer, owner = rng.choice(len(folk), size=2, replace=False)
        t, price = self.moment(day), rng.lognormal(9.4, 0.7)
        self.pay(t, folk[buyer], folk[owner], price)
        if rng.random() < 0.3:
            self.withdraw(t + rng.uniform(10, 300), folk[owner], price * rng.uniform(0.5, 0.95), folk[owner]["zone"])

    def withdraw(self, minute, account, amount, zone):
        """Cash comes out in notes, at most 20,000 a go, a few minutes apart."""
        left, first = amount, minute
        while left >= 500:
            piece = min(left, self.rng.choice([10000, 20000]))
            self.pay(minute, account, None, piece // 500 * 500, "ATM", zone)
            left -= piece
            minute += self.rng.uniform(1.5, 7)
        return first

    # ---------------------------------------------------------------- fraud
    def fraud(self, folk):
        rng = self.rng
        crews = []
        for _ in range(self.crews):
            zones = rng.choice(len(ZONES), size=3, replace=False)
            devices = []
            for _ in range(4):
                self._devices += 1
                devices.append(f"DEV-{self._devices:05d}")
            crews.append({"zones": zones, "devices": devices})
        for day in range(DAYS):
            for _ in range(self.rings_per_day):
                self.ring(day, crews[rng.integers(len(crews))], folk)

    def mule(self, crew, folk, start):
        rng = self.rng
        if rng.random() < 0.35:  # rented: a real person with an ordinary past
            person = folk[rng.integers(len(folk))]
            if person["mule_since"] is None:
                person["mule_since"] = float(start)
                return person
        # Careful crews give a mule its own phone; careless ones reuse a crew phone.
        device = crew["devices"][rng.integers(4)] if rng.random() < 0.6 else None
        account = self.account("mule", rng.integers(3, 300), rng.lognormal(9, 0.9), device=device)
        account["mule_since"] = float(start)
        for _ in range(rng.poisson(3)):  # warming up
            t = start - rng.uniform(0.2, 20) * MINUTES_PER_DAY
            if t > 0:
                self.pay(t, folk[rng.integers(len(folk))], account, rng.lognormal(6.3, 1.0))
                if rng.random() < 0.5:
                    self.pay(t + rng.uniform(30, 900), account, folk[rng.integers(len(folk))], rng.lognormal(5.8, 0.9))
        return account

    def ring(self, day, crew, folk):
        """Victims pay a mule, the money may hop once more, then it is withdrawn as cash."""
        rng = self.rng
        slow = rng.random() < 0.2
        start = self.moment(day)
        first = self.mule(crew, folk, start)
        span = rng.uniform(120, 420) if slow else rng.uniform(5, 60)
        victims = rng.integers(2, 12)
        paid = []
        for v in rng.choice(len(folk), size=victims, replace=False):
            if folk[v] is first:
                continue
            t, amount = start + rng.uniform(0, span), rng.lognormal(8.3, 0.9)
            self.pay(t, folk[v], first, amount)
            paid.append((t, amount))
        last_credit, total = max(t for t, _ in paid), sum(a for _, a in paid)

        hops = rng.random() < 0.5
        exit_account, ready = first, last_credit
        if hops:
            last = self.mule(crew, folk, last_credit)
            ready = last_credit + rng.uniform(2, 25)
            self.pay(ready, first, last, total * rng.uniform(0.9, 0.99), "IMPS")
            exit_account = last
            total *= 0.94

        zone = int(rng.choice(crew["zones"], p=[0.6, 0.25, 0.15])) if rng.random() < 0.85 else int(rng.integers(len(ZONES)))
        out = self.withdraw(ready + rng.lognormal(2.7, 0.8), exit_account, total * rng.uniform(0.85, 0.98), zone)
        first["mule_until"] = exit_account["mule_until"] = float(out)
        self.rings.append({
            "id": len(self.rings), "first_mule": first["id"], "exit_mule": exit_account["id"],
            "start": min(t for t, _ in paid), "cashout": out, "zone": zone, "total": float(round(total)),
            "victims": int(victims), "slow": int(slow), "hops": int(hops),
        })

    # ---------------------------------------------------------------- output
    def build(self):
        self.fraud(self.ordinary_life())
        self.txns.sort(key=lambda t: t[0])
        return self

    def save(self, path=DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE accounts (id TEXT PRIMARY KEY, kind TEXT, age_days INT, balance REAL, zone INT, device TEXT, mule_since REAL, mule_until REAL);
            CREATE TABLE txns (id INTEGER PRIMARY KEY, minute REAL, sender TEXT, receiver TEXT, amount REAL,
                               channel TEXT, device TEXT, zone INT);
            CREATE TABLE rings (id INTEGER PRIMARY KEY, first_mule TEXT, exit_mule TEXT, start REAL, cashout REAL,
                                zone INT, total REAL, victims INT, slow INT, hops INT);
        """)
        db.executemany("INSERT INTO accounts VALUES (:id,:kind,:age_days,:balance,:zone,:device,:mule_since,:mule_until)", self.accounts)
        db.executemany("INSERT INTO txns (minute,sender,receiver,amount,channel,device,zone) VALUES (?,?,?,?,?,?,?)", self.txns)
        db.executemany("INSERT INTO rings VALUES (:id,:first_mule,:exit_mule,:start,:cashout,:zone,:total,:victims,:slow,:hops)", self.rings)
        db.executescript("CREATE INDEX by_sender ON txns(sender, minute); CREATE INDEX by_receiver ON txns(receiver, minute);")
        db.commit()
        db.close()


if __name__ == "__main__":
    world = World().build()
    world.save()
    print(f"{len(world.accounts):,} accounts, {len(world.txns):,} transactions, {len(world.rings)} fraud rings -> {DB}")
