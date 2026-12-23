const $ = id => document.getElementById(id);
const rupees = n => '₹' + Math.round(n).toLocaleString('en-IN');
const SPEED = 3;                       // simulated minutes per real second

let ids = [], game, frame;

const get = async (url, options) => {
  const res = await fetch(url, options);
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail || 'Something went wrong');
  return body;
};
const el = (tag, cls, text) => Object.assign(document.createElement(tag), { className: cls || '', textContent: text ?? '' });
const time = at => {
  const m = Math.floor(game.clock + at) % 1440;
  return `${String(m / 60 | 0).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
};

// ------------------------------------------------------------------ setting up a case
async function deal(id) {
  cancelAnimationFrame(frame);
  game = await get(`/api/cases/${id}`);
  Object.assign(game, { now: 0, shown: 0, running: false, over: false, frozen: null, held: {} });
  $('verdict').hidden = $('report').hidden = true;
  $('play').disabled = false;
  $('play').textContent = 'Start the clock';
  $('status').textContent = 'Six accounts, one crew. Take a look at the ages and balances first.';
  $('books').replaceChildren(...game.suspects.map(book));
  tick();
}

function book(s) {
  const card = el('article', 'book');
  card.id = s.id;
  const head = el('header');
  head.append(el('span', '', s.id));
  const age = s.age_days < 365 ? `${s.age_days} days old` : `${(s.age_days / 365).toFixed(1)} years old`;
  const foot = el('footer'), freeze = el('button', '', 'Freeze');
  freeze.disabled = true;
  freeze.setAttribute('aria-label', `Freeze ${s.id}`);
  freeze.onclick = () => pull(s.id);
  foot.append(el('b', '', '₹0'), freeze);
  card.append(head, el('span', 'who', `${age}, usually holds ${rupees(s.balance)}`), el('ol'), foot);
  game.held[s.id] = 0;
  return card;
}

// ------------------------------------------------------------------ the clock
function tick() {
  $('clock').textContent = time(game.now);
  $('progress').style.width = `${100 * game.now / game.length}%`;
  while (game.shown < game.events.length && game.events[game.shown].at <= game.now) land(game.events[game.shown++]);
  if (game.now >= game.length) finish();
}

function run(last) {
  frame = requestAnimationFrame(t => {
    if (!game.running) return;
    game.now = Math.min(game.length, game.now + Math.min(t - last, 100) / 1000 * SPEED);
    tick();
    if (!game.over) run(t);
  });
}

// A freeze stops money leaving. If it also stopped the handover, the second mule has nothing to withdraw.
function refused(e) {
  if (!game.frozen || e.at < game.frozenAt) return false;
  const { first, exit } = game.answer;
  return e.from === game.frozen || (e.zone && e.from === exit && game.frozen === first && escaped({ [first]: game.frozenAt }) === 0);
}

function land(e) {
  const stop = refused(e);
  for (const side of ['to', 'from']) {
    const card = e[side] && $(e[side]);
    if (!card) continue;
    const row = el('li', stop ? 'stopped' : e.zone ? 'cash' : side === 'from' ? 'out' : '');
    const label = stop ? 'Refused' : e.zone ? `Cash, ${e.zone}` : side === 'to' ? `from ${e.from.slice(4)}` : `to ${e.to.slice(4)}`;
    const amount = side === 'to' ? e.amount : -e.amount;
    row.append(el('span', '', time(e.at)), el('span', '', label), el('span', '', (amount > 0 ? '+' : '−') + rupees(Math.abs(amount))));
    card.querySelector('ol').prepend(row);
    if (!stop) game.held[card.id] += amount;
    card.querySelector('footer b').textContent = rupees(Math.max(0, game.held[card.id]));
  }
}

function pull(id) {
  if (!game.running || game.frozen) return;
  game.frozen = id;
  game.frozenAt = game.now;
  $(id).classList.add('frozen');
  $(id).insertBefore(el('span', 'tag', `Frozen at ${time(game.now)}`), $(id).querySelector('ol'));
  document.querySelectorAll('.book button').forEach(b => b.disabled = true);
  $('status').textContent = 'Frozen. Letting the rest of the hour play out.';
}

// ------------------------------------------------------------------ who saved what
// Cash that got out, given which accounts were frozen and when.
function escaped(freezes) {
  const { first, exit } = game.answer, at = a => freezes[a] ?? Infinity;
  const handover = first === exit ? null : game.events.find(e => e.from === first && e.to === exit);
  if (handover && at(first) <= handover.at) return 0;
  return game.events.filter(e => e.from === exit && e.zone && e.at >= game.answer.cashout - .1 && e.at < at(exit)).reduce((s, e) => s + e.amount, 0);
}

function finish() {
  game.running = false;
  game.over = true;
  $('play').disabled = true;
  $('play').textContent = 'Finished';
  document.querySelectorAll('.book button').forEach(b => b.disabled = true);
  const stolen = escaped({});
  const you = stolen - escaped(game.frozen ? { [game.frozen]: game.frozenAt } : {});
  const its = Object.fromEntries(game.alerts.map(a => [a.account, a.at]));
  const model = stolen - escaped(its);
  const right = game.answer.mules.includes(game.frozen);
  for (const m of game.answer.mules) {
    $(m).classList.add('guilty');
    $(m).insertBefore(el('span', 'tag bad', m === game.answer.first ? 'Took the victims’ money' : 'Took it to the ATM'), $(m).querySelector('ol'));
  }
  $('status').textContent = you === stolen ? `The crew went to an ATM in ${game.answer.zone} and left with nothing.` : `The crew left an ATM in ${game.answer.zone} with ${rupees(stolen - you)}.`;

  const title = !game.frozen ? 'You didn’t freeze anyone.' : !right ? 'Wrong account. That person was innocent.' : you > 0 ? 'You got it.' : 'Right account, too late.';
  const mine = el('div'), theirs = el('div');
  mine.append(el('h3', '', 'You'), el('div', 'money', `${rupees(you)} saved`), el('p', '', game.frozen ? `Froze ${game.frozen} at ${time(game.frozenAt)}.` : 'No freeze.'));
  const hit = game.alerts.find(a => game.answer.mules.includes(a.account));
  const innocent = game.alerts.filter(a => !game.answer.mules.includes(a.account)).length;
  theirs.append(el('h3', '', 'The model'), el('div', 'money', `${rupees(model)} saved`),
    el('p', '', hit ? `Flagged ${hit.account} at ${time(hit.at)}. ${hit.reasons.join('. ')}.` : 'It missed this one.'));
  if (innocent) theirs.append(el('p', '', `It also flagged ${innocent} innocent account${innocent > 1 ? 's' : ''} in this hour.`));
  if (hit) {
    const ask = el('button', '', 'Read the investigator’s report');
    ask.onclick = () => investigate(hit.account, ask);
    theirs.append(ask);
  }
  $('verdict').replaceChildren(el('h2', '', title), mine, theirs);
  $('verdict').hidden = false;
}

async function investigate(account, button) {
  button.disabled = true;
  button.textContent = 'Following the money…';
  try {
    const r = await get(`/api/cases/${game.id}/investigate/${account}`, { method: 'POST' });
    const list = el('ul');
    for (const f of r.findings) {
      const item = el('li', '', f.claim + ' ');
      item.append(el('span', 'small', f.real.length ? `Payments ${f.real.slice(0, 6).join(', ')}${f.real.length > 6 ? ` and ${f.real.length - 6} more` : ''}` : ''));
      if (f.invented.length) item.append(' ', el('span', 'fake', `Made up: ${f.invented.join(', ')}`));
      list.append(item);
    }
    const places = r.place.zones.map(z => z.name).join(', then ');
    const why = r.place.linked_accounts.length ? `because ${r.place.linked_accounts.length} connected account(s) withdrew there before` : 'from where flagged accounts usually withdraw, since nothing links this one to an earlier case';
    $('report').replaceChildren(el('h2', '', `Recommendation: ${r.decision}`), el('p', '', r.summary), list,
      el('p', '', `Send someone to ${places}. That guess comes ${why}.`),
      el('p', '', `Cash usually leaves about ${r.minutes_left.usual} minutes after an alert, and sometimes in ${r.minutes_left.fast}.`),
      el('p', 'small', r.author === 'ai' ? `Written by the AI after ${r.steps.length} lookups. Every payment number was checked against the data.` : 'Written by fixed rules, because no AI key is set. Every payment number was checked against the data.'));
    $('report').hidden = false;
    button.textContent = 'Report below';
  } catch (error) {
    button.disabled = false;
    button.textContent = error.message + ' Try again';
  }
}

// ------------------------------------------------------------------ results
const percent = x => Math.round(x * 100) + '%';
async function results() {
  const r = await get('/api/results'), best = r.models[r.chosen].test, rule = r.models['three-strikes rule'].test;
  $('headline').textContent = `On 13 days it had never seen, it caught ${best.stopped_in_time} of ${best.rings} rings while the money was still in the bank, usually with ${Math.round(best.median_warning_min)} minutes to spare. A simple rule caught ${rule.stopped_in_time}.`;
  $('bars').replaceChildren(...Object.entries(r.models).map(([name, m]) => {
    const row = el('div', 'row' + (name === r.chosen ? ' best' : '')), holder = el('div'), bar = el('i');
    bar.style.width = percent(m.test.stopped_share);
    holder.append(bar);
    row.append(el('span', '', name[0].toUpperCase() + name.slice(1)), holder, el('span', '', `${percent(m.test.stopped_share)} stopped`));
    return row;
  }));
  $('hard').replaceChildren(...Object.entries(r.hard_cases).map(([name, h]) => el('li', '', `${name[0].toUpperCase() + name.slice(1)}: ${h.stopped_in_time} of ${h.rings} stopped`)));
  const p = r.places;
  $('places').textContent = `The real area is in its top three guesses ${percent(p.top3)} of the time. Always naming the three busiest areas gets ${percent(p.busiest_zones_top3)}. When a phone or transfer links the account to an earlier case, it rises to ${percent(p.linked_top3)}. This is the weakest part of the project.`;
}

$('play').onclick = () => {
  game.running = !game.running;
  $('play').textContent = game.running ? 'Pause' : 'Carry on';
  if (!game.frozen) document.querySelectorAll('.book button').forEach(b => b.disabled = !game.running);
  $('status').textContent = game.running ? 'Money is moving. Newest payments are on top.' : 'Paused.';
  if (game.running) run(performance.now());
};
$('next').onclick = () => deal(ids[(ids.indexOf(game.id) + 1) % ids.length]);

get('/api/cases').then(list => { ids = list; return deal(ids[Math.random() * ids.length | 0]); }).catch(e => $('status').textContent = e.message);
results().catch(e => $('headline').textContent = e.message);
