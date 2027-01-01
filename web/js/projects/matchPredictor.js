import { formatUpdated } from "../api.js";
import { createPitch } from "../pitch.js";
import { kitColours, teamInfo } from "../teams.js";

const KEYS = ["home", "draw", "away"];
const CLOSE_CALL = 0.05;   // top two outcomes within 5 points: too close to call
let firstRender = true;    // the entrance animation plays once per page load

const pct = (x) => Math.round(x * 100);
const clarity = (m) => Math.max(...Object.values(m.probs));
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function utcDate(iso, options) {
  return new Date(iso).toLocaleDateString("en-GB", { ...options, timeZone: "UTC" });
}

function dayLong(iso) {
  return utcDate(iso, { weekday: "long", day: "numeric", month: "long" });
}

function dayShort(iso) {
  return utcDate(iso, { weekday: "short", day: "numeric", month: "short" });
}

function rangeLabel(first, last) {
  if (first === last) return dayLong(first);
  const sameMonth = first.slice(0, 7) === last.slice(0, 7);
  const left = utcDate(first, sameMonth
    ? { weekday: "long", day: "numeric" }
    : { weekday: "long", day: "numeric", month: "long" });
  return `${left} to ${dayLong(last)}`;
}

function verdict(m) {
  const ranked = KEYS.map((k) => [k, m.probs[k]]).sort((a, b) => b[1] - a[1]);
  if (ranked[0][1] - ranked[1][1] < CLOSE_CALL) {
    return { key: null, text: "Too close to call" };
  }
  const key = ranked[0][0];
  const text = key === "draw" ? "Leans towards a draw" : `Leans ${key === "home" ? m.home : m.away}`;
  return { key, text };
}

function teamName(name) {
  const box = el("div", "team", name);
  box.dataset.team = name;
  return box;
}

function ordinal(n) {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${{ 1: "st", 2: "nd", 3: "rd" }[n % 10] ?? "th"}`;
}

// ---------- league positions (from the Table tab's data) ----------

const TABLE_URL = "data/league_table.json";

// Returns a Map of team name to league position, or null if the table is unavailable.
async function loadPositions() {
  try {
    const response = await fetch(TABLE_URL);
    if (!response.ok) return null;
    const table = await response.json();
    return new Map((table.rows ?? []).map((r) => [r.team, r.pos]));
  } catch {
    return null;
  }
}

function marketNote(matches) {
  const missing = matches.filter((m) => !m.market).length;
  let text = "Bookmakers shows the average pre-match odds as percentages, with the bookmakers' margin removed. " +
    "The model uses these odds as one of its inputs, so the two often agree.";
  if (missing > 0) {
    text += ` Odds were not published yet for ${missing} of these matches.`;
  }
  return el("p", "trust score-note", text);
}

// Three coloured segments, sized by chance. Drawn as decoration: the numbers are always beside it.
function tape(m, leadKey) {
  const box = el("span", "tape");
  box.setAttribute("aria-hidden", "true");
  for (const key of KEYS) {
    const seg = el("i", key === leadKey ? "lean" : "");
    seg.dataset.key = key;
    seg.style.setProperty("--p", m.probs[key] * 100);
    box.append(seg);
  }
  return box;
}

// One match in the list: a button that puts the match on the pitch.
function fixture(m, index, onPick) {
  const kit = kitColours(m.home, m.away);
  const v = verdict(m);

  const row = el("button", "fixture");
  row.type = "button";
  row.style.setProperty("--row", index);
  row.style.setProperty("--home", kit.home);
  row.style.setProperty("--away", kit.away);
  row.setAttribute("aria-label",
    `${m.home} ${pct(m.probs.home)} percent, draw ${pct(m.probs.draw)} percent, ` +
    `${m.away} ${pct(m.probs.away)} percent. ${v.text}. ${dayShort(m.date)}.`);

  const sides = el("span", "sides");
  sides.append(el("span", "team", m.home), el("span", "team away", m.away));

  const figures = el("span", "figures");
  for (const key of KEYS) {
    figures.append(el("span", key === v.key ? "lean" : "", `${key === "draw" ? "Draw " : ""}${pct(m.probs[key])}%`));
  }

  row.append(el("span", "when", dayShort(m.date)), sides, tape(m, v.key), figures);
  row.addEventListener("click", () => onPick(m));
  return row;
}

// ---------- the stage: one match in full, drawn on a pitch ----------

function bigFigure(label, value, side, position) {
  const box = el("div", `big ${side}`);
  const name = el("h2", "team", label);
  if (position) {
    const tag = el("span", "table-pos", ordinal(position));
    tag.title = "League position";
    name.append(tag);
  }
  const num = el("div", "num", String(pct(value)));
  num.append(el("span", "pc", "%"));
  box.append(name, num);
  return box;
}

function fact(title, items, valueFirst = false) {
  const box = el("div", "fact");
  box.append(el("h3", "", title));
  const line = el("p");
  for (const [label, value] of items) {
    const item = el("span", "pair");
    const parts = [el("span", "", label), el("b", "", value)];
    item.append(...(valueFirst ? parts.reverse() : parts));
    line.append(item);
  }
  box.append(line);
  return box;
}

function facts(m, score) {
  const box = el("div", "facts");
  const home = teamInfo(m.home).code;
  const away = teamInfo(m.away).code;
  if (score?.top_scores?.length) {
    box.append(fact("Likeliest scores",
      score.top_scores.map((t) => [`${pct(t.p)}%`, `${t.home}${DASH}${t.away}`]), true));
  }
  if (score?.expected_goals) {
    box.append(fact("Expected goals",
      [[home, score.expected_goals.home.toFixed(1)], [away, score.expected_goals.away.toFixed(1)]]));
  }
  if (m.market) {
    box.append(fact("Bookmakers",
      [[home, `${pct(m.market.home)}%`], ["Draw", `${pct(m.market.draw)}%`], [away, `${pct(m.market.away)}%`]]));
  }
  return box;
}

// Draws the chosen match. `context` fills in later with league positions and scores.
function createStage(onStep) {
  const node = el("section", "stage");
  node.setAttribute("aria-label", "Selected match");
  const top = el("div", "stage-top");
  const lead = el("p", "stage-lead");
  lead.setAttribute("aria-live", "polite");
  const steps = el("div", "steps");
  for (const [by, label, d] of [[-1, "Previous match", "M14 6l-6 6 6 6"], [1, "Next match", "M10 6l6 6-6 6"]]) {
    const button = el("button");
    button.type = "button";
    button.setAttribute("aria-label", label);
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
    button.addEventListener("click", () => onStep(by));
    steps.append(button);
  }
  top.append(lead, steps);

  const figures = el("div", "stage-figures");
  const pitch = createPitch();
  const key = el("p", "pitch-key");
  const details = el("div", "stage-facts");
  node.append(top, figures, pitch.node, key, details);

  return {
    node,
    draw(m, animate) {
      pitch.show(m.probs, kitColours(m.home, m.away), m.market, animate);
    },
    write(m, context) {
      lead.textContent = `${verdict(m).text}, ${dayLong(m.date)}`;
      figures.replaceChildren(
        bigFigure(m.home, m.probs.home, "home", context.positions?.get(m.home)),
        bigFigure("Draw", m.probs.draw, "draw"),
        bigFigure(m.away, m.probs.away, "away", context.positions?.get(m.away)),
      );
      key.textContent = "The more of the pitch a side covers, the likelier it is to win. The open middle is the draw." +
        (m.market ? " Dashed lines show where the bookmakers would split it." : "");
      details.replaceChildren(facts(m, context.scores?.get(scoreKey(m))));
    },
  };
}

function groupByDay(entries) {
  const groups = new Map();
  for (const entry of entries) {
    if (!groups.has(entry.m.date)) groups.set(entry.m.date, []);
    groups.get(entry.m.date).push(entry);
  }
  return [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
}

// The entries in the order the list shows them.
function ordered(entries, mode) {
  if (mode === "day") return groupByDay(entries).flatMap(([, group]) => group);
  return [...entries].sort((a, b) => clarity(b.m) - clarity(a.m));
}

// Moves the existing rows into the chosen layout (it never rebuilds them).
function drawList(list, entries, mode) {
  list.replaceChildren();

  if (mode === "day") {
    for (const [date, group] of groupByDay(entries)) {
      const section = el("section", "day");
      const head = el("div", "day-head");
      head.append(
        el("h2", "", dayLong(date)),
        el("span", "", group.length === 1 ? "1 match" : `${group.length} matches`),
      );
      section.append(head, ...group.map((entry) => entry.row));
      list.append(section);
    }
    return;
  }

  const flat = el("section", "fixtures-flat");
  flat.append(...ordered(entries, mode).map((entry) => entry.row));
  list.append(flat);
}

// Gives every row a temporary name so the browser can glide each one to its new place.
function withSortTransition(rows, change) {
  if (!document.startViewTransition || prefersReducedMotion()) {
    change();
    return;
  }
  rows.forEach((row, i) => { row.style.viewTransitionName = `fx-${i}`; });
  const clear = () => rows.forEach((row) => { row.style.viewTransitionName = ""; });
  document.startViewTransition(change).finished.then(clear, clear);
}

// True once the day after the round's last match has started (UTC), i.e. every game is over.
function roundIsOver(lastDate, now = new Date()) {
  const dayAfter = new Date(`${lastDate}T00:00:00Z`);
  dayAfter.setUTCDate(dayAfter.getUTCDate() + 1);
  return now >= dayAfter;
}

function trustNote(data) {
  const model = data.model;
  let text = "";
  if (model?.test_matches) {
    text += `On the latest ${model.test_matches} matches the model picked ${pct(model.accuracy)}% ` +
      `of results correctly, against ${pct(model.baseline_accuracy)}% for always choosing the most ` +
      `common result. Probability score (log loss, lower is better): ${model.log_loss} against ` +
      `${model.baseline_log_loss}. `;
  }
  text += `${formatUpdated(data.generated_at)}.`;
  return el("p", "trust", text);
}

// ---------- experimental score predictions (separate goal model) ----------

const SCORES_URL = "data/score_predictions.json";   // relative to the HTML page, like other fetches
const DASH = "\u2013";

const scoreKey = (m) => `${m.date}|${m.home}|${m.away}`;

// Returns a Map of scores by match, or null when the file is missing or belongs to another run.
async function loadScores(data) {
  try {
    const response = await fetch(SCORES_URL);
    if (!response.ok) return null;
    const scores = await response.json();
    if (!scores.predictions_generated_at || scores.predictions_generated_at !== data.generated_at) return null;
    return new Map((scores.matches ?? []).map((s) => [scoreKey(s), s]));
  } catch {
    return null;
  }
}

function scoreNote() {
  return el("p", "trust score-note",
    "Scores come from a separate goal model (Dixon-Coles), rescaled to agree with the win and draw chances. " +
    "They are experimental and have not been checked on live matches yet. " +
    "In back-tests, even the likeliest exact score happened in only about one match in ten.");
}

export function render(container, data) {
  const matches = data.matches ?? [];
  const dates = matches.map((m) => m.date).sort();

  const head = el("div", "view-head");
  const titles = el("div");
  titles.append(
    el("h1", "view-title", "Next matchweek"),
    el("p", "view-sub", dates.length ? rangeLabel(dates[0], dates[dates.length - 1]) : "Waiting for fixtures"),
  );
  head.append(titles);
  container.append(head);

  if (matches.length === 0) {
    container.append(
      el("div", "notice", data.message || "No fixtures yet. Predictions appear here once the next round is published."),
      trustNote(data),
    );
    return;
  }

  if (roundIsOver(dates[dates.length - 1])) {
    container.append(el("div", "notice",
      "This round has finished. Predictions for the next round have not been published yet, " +
      "so the matches below are the last ones the model predicted."));
  }

  const context = { positions: null, scores: null };
  const layout = el("div", "match-layout");
  const list = el("div", "fixture-list");
  if (firstRender) list.classList.add("enter");

  let mode = "day";
  let current = null;
  const stage = createStage(step);

  function select(m, animate = true) {
    current = m;
    for (const entry of entries) entry.row.setAttribute("aria-pressed", String(entry.m === m));
    stage.draw(m, animate && !prefersReducedMotion());
    stage.write(m, context);
  }

  // Where the stage sits above the list (phones), bring it back into view after a pick.
  function pick(m) {
    select(m);
    if (stage.node.getBoundingClientRect().top < 0) {
      stage.node.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth" });
    }
  }

  // Previous and next follow the order on screen, and wrap around at the ends.
  function step(by) {
    const order = ordered(entries, mode);
    const at = order.findIndex((entry) => entry.m === current);
    select(order[(at + by + order.length) % order.length].m);
  }

  const entries = matches.map((m, i) => ({ m, row: fixture(m, i, pick) }));
  const rows = entries.map((entry) => entry.row);

  const options = [["day", "By day"], ["clarity", "Clearest first"]];
  const buttons = options.map(([value, label]) => {
    const button = el("button", "", label);
    button.type = "button";
    button.addEventListener("click", () => {
      if (mode === value) return;
      mode = value;
      syncPressed();
      list.classList.remove("enter");           // moving a row would replay its sweep
      withSortTransition(rows, () => drawList(list, entries, mode));
    });
    return button;
  });

  const syncPressed = () => {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(options[i][0] === mode)));
  };
  syncPressed();

  const control = el("div", "seg-control");
  control.setAttribute("role", "group");
  control.setAttribute("aria-label", "Order of matches");
  control.append(...buttons);
  drawList(list, entries, mode);
  const side = el("div", "match-side");
  side.append(control, list);
  layout.append(stage.node, side);

  const more = el("details", "about");
  more.append(el("summary", "", "How these numbers are made"));
  if (matches.some((m) => m.market)) more.append(marketNote(matches));
  container.append(layout, trustNote(data), more);

  // start on the next match still to come
  const today = new Date().toISOString().slice(0, 10);
  const byDate = ordered(entries, "day");
  select((byDate.find((entry) => entry.m.date >= today) ?? byDate[0]).m, firstRender);
  firstRender = false;

  // positions and scores are extra context; they join the stage when they load.
  // If the reader has already left this tab, `list` is detached and we stop.
  loadPositions().then((positions) => {
    if (!positions || !list.isConnected) return;
    context.positions = positions;
    stage.write(current, context);
  });
  loadScores(data).then((scores) => {
    if (!scores || !list.isConnected) return;
    context.scores = scores;
    stage.write(current, context);
    if (matches.some((m) => scores.get(scoreKey(m))?.top_scores?.length)) more.append(scoreNote());
  });
}
