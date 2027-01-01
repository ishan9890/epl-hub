import { formatUpdated } from "../api.js";
import { kitColours } from "../teams.js";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const pct = (x) => `${Math.round(x * 100)}%`;
const KEYS = ["home", "draw", "away"];

function formatDay(iso) {
  return new Date(iso).toLocaleDateString("en-GB", {
    weekday: "long", day: "numeric", month: "long", timeZone: "UTC",
  });
}

function formatLongDate(iso) {
  return new Date(iso).toLocaleDateString("en-GB", {
    day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
  });
}

function outcomeText(m, key) {
  return key === "draw" ? "Draw" : `${key === "home" ? m.home : m.away} win`;
}

function pickText(m) {
  return `${outcomeText(m, m.pick)} (${pct(m.probs[m.pick])})`;
}

function stat(value, label, compare) {
  const box = el("div", "stat");
  box.append(el("span", "num", value), el("span", "lbl", label));
  if (compare) box.append(el("span", "cmp", compare));
  return box;
}

// Model and bookmakers, scored on exactly the same matches.
function marketComparison(market) {
  const box = el("div", "versus");
  box.append(el("p", "board-label", "Against the bookmakers"));
  const gap = market.model_log_loss - market.market_log_loss;
  const board = el("div", "board");
  board.append(
    stat(pct(market.market_accuracy), "picked correctly by the bookmakers", `Model ${pct(market.model_accuracy)}.`),
    stat(market.market_log_loss.toFixed(3), "bookmakers' log loss", `Model ${market.model_log_loss.toFixed(3)}.`),
  );
  const lead = gap === 0 ? "They are level so far."
    : `${gap < 0 ? "The model is" : "The bookmakers are"} ahead so far.`;
  box.append(
    board,
    el("p", "", `${lead} Both are scored on the same ${market.n} matches.`),
    el("p", "muted", "Bookmakers means the average pre-match odds with the margin removed. " +
      "Beating them is much harder than beating the baseline." +
      (market.n < 100 ? " With this few matches, the gap between the two is mostly luck." : "")),
  );
  return box;
}

function scoreboard(summary) {
  const box = el("div", "notice scoreboard");
  if (!summary || summary.matches_played === 0) {
    const waiting = summary?.matches_pending ?? 0;
    box.textContent = waiting > 0
      ? `Waiting for the first predicted round to finish (${waiting} matches pending).`
      : "No predicted matches have been played yet.";
    return box;
  }

  const n = summary.matches_played;
  const ahead = summary.log_loss < summary.baseline_log_loss;
  const headline = el("p", "board-verdict",
    ahead ? "Ahead of the simple baseline so far" : "Not ahead of the simple baseline yet");
  headline.dataset.ok = String(ahead);

  const board = el("div", "board");
  board.append(
    stat(pct(summary.accuracy), "results picked correctly",
      `Baseline ${pct(summary.baseline_accuracy)}. Typical error about ±${pct(summary.accuracy_se)}.`),
    stat(summary.log_loss.toFixed(3), "log loss, lower is better",
      `Baseline ${summary.baseline_log_loss.toFixed(3)}.`),
  );
  const rounds = summary.rounds === 1 ? "1 round" : `${summary.rounds} rounds`;
  box.append(
    headline,
    board,
    el("p", "", `Scored so far: ${n} matches in ${rounds}` +
      (summary.matches_pending ? `, plus ${summary.matches_pending} not played yet.` : ".")),
    el("p", "muted", "The baseline always picks the most common result and uses past home, draw and away rates " +
      "as its probabilities. A useful model has to beat it."),
  );
  if (n < 100) {
    box.append(el("p", "muted",
      "Small sample: with this few matches the numbers are mostly luck. " +
      "Wait for several more rounds before judging the model."));
  }

  if (summary.market) box.append(marketComparison(summary.market));

  const draws = summary.draws_by_model ?? [];
  if (draws.length > 0) {
    const watch = el("details", "draw-watch");
    watch.append(el("summary", "board-label", "Draws: predicted against actual"));
    box.append(watch);
    for (const d of draws) {
      watch.append(el("p", "",
        `${d.model_name}: ${d.draws} of ${d.n} matches ended in a draw (${pct(d.draw_actual_share)}). ` +
        `Its average draw chance was ${pct(d.draw_predicted_mean)}.`));
    }
    watch.append(el("p", "muted",
      "Back-tests of the current Elo model found that it gives draws a slightly lower chance than their real frequency, " +
      "so this is watched here. A few rounds cannot show whether that is real."));
  }
  return box;
}

function matchRow(m, withPrediction) {
  const played = Boolean(m.result);
  const row = el("div", withPrediction ? "fixture res" : "fixture res plain");

  const line = el("div", "res-line");
  line.append(
    el("span", "team", m.home),
    el("span", played ? "score" : "score pending", played ? m.score.replace("-", "–") : "v"),
    el("span", "team away", m.away),
  );
  row.append(line);
  if (!withPrediction) return row;

  const colours = kitColours(m.home, m.away);
  const tape = el("div", "tape");
  tape.style.setProperty("--home", colours.home);
  tape.style.setProperty("--away", colours.away);
  tape.setAttribute("role", "img");
  let label = `Predicted: ${m.home} ${pct(m.probs.home)}, draw ${pct(m.probs.draw)}, ${m.away} ${pct(m.probs.away)}.`;
  if (played) {
    tape.dataset.result = m.result;   // fades the outcomes that did not happen
    label += ` Result: ${outcomeText(m, m.result)}.`;
  }
  tape.setAttribute("aria-label", label);
  for (const key of KEYS) {
    const seg = document.createElement("i");
    seg.dataset.key = key;
    seg.style.setProperty("--p", String(m.probs[key] * 100));
    if (key === m.pick) seg.className = "lean";
    tape.append(seg);
  }
  row.append(tape);

  const verdict = el("span", "verdict");
  if (!played) {
    verdict.textContent = "Not played yet";
  } else {
    verdict.dataset.ok = String(m.correct);
    const mark = el("span", "vmark", m.correct ? "✓" : "✗");
    mark.setAttribute("aria-hidden", "true");
    const text = m.correct ? "Correct" : `Wrong, gave it ${pct(m.probs[m.result])}`;
    verdict.append(mark, el("span", "", text));
  }
  const meta = el("div", "meta");
  meta.append(el("span", "", `Predicted: ${pickText(m)}`), verdict);
  row.append(meta);
  return row;
}

// One mark per match, filled when the pick was right, so rounds can be compared without opening them.
function roundMarks(round) {
  const box = el("span", "round-marks");
  box.setAttribute("aria-hidden", "true");   // the summary line says "5 of 10 correct"
  for (const m of round.matches) {
    const mark = el("i");
    if (m.result) mark.dataset.ok = String(m.correct);
    box.append(mark);
  }
  return box;
}

function roundBlock(round, open) {
  const details = el("details", "round");
  details.open = open;

  const head = el("summary");
  const title = el("span", "round-title");
  title.append(
    el("strong", "", round.label),
    ...(round.has_predictions ? [] : [el("span", "chip", "No predictions made")]),
  );
  if (round.played > 0 && round.has_predictions) title.append(roundMarks(round));
  head.append(title);

  if (round.has_predictions) {
    const stats = el("span", "round-stats");
    if (round.played > 0) {
      stats.append(
        el("span", "", `${round.correct} of ${round.played} correct`),
        el("span", "", `Log loss ${round.log_loss.toFixed(3)}`),
        el("span", "", `Baseline log loss ${round.baseline_log_loss.toFixed(3)}`),
      );
      if (typeof round.market_log_loss === "number") {
        stats.append(el("span", "", `Bookmakers log loss ${round.market_log_loss.toFixed(3)}`));
      }
      if (round.pending) stats.append(el("span", "", `${round.pending} not played yet`));
    } else {
      stats.append(el("span", "", `Waiting for results, ${round.pending} matches`));
    }
    head.append(stats);
  }
  details.append(head);
  if (round.has_predictions) details.append(el("p", "muted", `Model: ${round.model_name}`));

  const days = new Map();
  for (const m of round.matches) {
    if (!days.has(m.date)) days.set(m.date, []);
    days.get(m.date).push(m);
  }
  for (const [date, matches] of days) {
    const day = el("section", "day");
    const dayHead = el("div", "day-head");
    dayHead.append(
      el("h3", "", formatDay(date)),
      el("span", "", `${matches.length} match${matches.length === 1 ? "" : "es"}`),
    );
    day.append(dayHead);
    for (const m of matches) day.append(matchRow(m, round.has_predictions));
    details.append(day);
  }
  return details;
}

export function render(container, data) {
  const head = el("div", "view-head");
  const titles = el("div");
  titles.append(
    el("h1", "view-title", "Results"),
    el("p", "view-sub", formatUpdated(data.generated_at)),
  );
  head.append(titles);
  container.append(head, scoreboard(data.summary));

  const rounds = data.rounds ?? [];
  if (rounds.length === 0) {
    container.append(el("div", "notice", data.message || "No results yet."));
    return;
  }
  // Open the two most recent rounds that have results. A round still waiting for
  // its first result starts closed: the Predictions tab already shows it.
  let toOpen = 2;
  for (const round of rounds) {
    const hasResults = !round.has_predictions || round.played > 0;
    const open = hasResults && toOpen > 0;
    if (open) toOpen -= 1;
    container.append(roundBlock(round, open));
  }

  if (data.tracking_started) {
    container.append(el("p", "trust",
      `Predictions have been saved before kickoff since the round starting ` +
      `${formatLongDate(data.tracking_started)}. Earlier rounds show results only, ` +
      `because no predictions were made for them.`));
  }
}
