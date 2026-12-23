# CASHGUARD

When someone is scammed in India, the money lands in a "mule" account and is usually withdrawn as cash soon after. By the time a complaint is filed, it's gone. CASHGUARD watches payments as they arrive and tries to flag the mule while the money is still in the bank.

You can play it: watch six accounts for an hour, freeze the one you don't trust, and see whether you beat the model.

![Playing a case](docs/game.png)

I started this for Smart India Hackathon 2026. The hackathon version looked good, but its demo scores were partly hard-coded. This is a rebuild where every number comes from a model tested on days it hasn't seen.

## Results

On 13 unseen days of a simulated bank, with a budget of about five false alarms a day:

| Method | Rings stopped before the cash left | False alarms a day |
|---|---|---|
| Simple rule | 49 of 104 (47%) | 4.2 |
| Logistic regression | 92 of 104 (88%) | 2.8 |
| Random forest | 85 of 104 (82%) | 2.5 |
| **Gradient boosting** | **92 of 104 (88%)** | **3.0** |

Half the alerts came at least 44 minutes before the withdrawal. I also trained and tested on five other simulated banks. Gradient boosting stopped 88% on average, from 85% on the worst bank to 94% on the best.

**All data is simulated.** Real bank data is private, so I wrote the bank and the fraud myself. The results show the approach works on that behaviour, not that it would work at a real bank.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m cashguard.train     # makes the bank, trains, prints the table above
python run.py                 # http://localhost:8000
pytest                        # tests
```

The investigator can use an AI model. Copy `.env.example` to `.env` and add a Meta Muse key. Without one, it writes a simpler report from rules, and the page says so.

## How it works

```
world.py      invents a bank: 3,600 accounts, 179,000 payments, 360 fraud rings
   ↓
features.py   reads payments in order and describes the receiver: how many people paid it
              this hour, how that compares with its balance, how many accounts share its phone
   ↓
train.py      learns from days 0-23, sets the alarm level on days 24-31, reports days 32-44
   ↓
hideouts.py   follows shared phones and transfers to earlier cases to guess the ATM area
   ↓
cases.py      replays unseen days for the game
investigator.py   writes a case report and checks every payment it cites
```

## Things I got wrong first

- **100% accuracy.** My first innocent customers were too simple, so anything unusual was guilty. I added salaries, small sellers, group collections and one-off sales.
- **"New" meant guilty.** Only mules appeared from nowhere, so the model flagged them on their first payment. I added quiet accounts and let crews warm up new ones.
- **Rented accounts stayed guilty.** Someone who rented out an account was labelled a mule even when buying groceries a week later. The label now covers only the time it was being used.

## What's weak

- Guessing the ATM area is right within three guesses 52% of the time, against 37% for always naming the busiest areas. With a link to an earlier case it rises to 77%.
- Mules who rent an old, normal account are the hardest: 26 of 37 rings stopped.
- The AI investigator's loop is tested with a scripted stand-in. I haven't measured the quality of real AI reports.

## Built with

Python, scikit-learn, NetworkX, FastAPI, SQLite, and plain HTML, CSS and JavaScript. I used Claude Code as a coding assistant.
