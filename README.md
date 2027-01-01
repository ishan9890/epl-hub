# EPL Hub ⚽

A small end-to-end machine learning project that predicts the **next Premier League matchweek** and scores every prediction against what actually happened. Built as a learning project: Python for data and ML, plain JavaScript for the site.

The site has five tabs:

- **Predictions:** home win, draw and away win probabilities for the next round, with the bookmakers' percentages beside them and experimental score predictions
- **Table:** the league table with each club's recent form
- **Season:** a simulated final table with title, top-five and relegation chances
- **Ratings:** each club's Elo rating through the season
- **Results:** every archived prediction scored against the real result

**Live site:** https://epl-hub-m1bk.onrender.com

> **Not betting advice.** Football is noisy. These are probabilities from a simple model, not guarantees. This project is not affiliated with the Premier League.

![EPL Hub screenshot](docs/screenshot.png)

## How it works

```
PYTHON PIPELINE (runs on GitHub Actions, or by hand)      STATIC WEBSITE (in the browser)
  download results + fixtures                               reads web/data/*.json
  -> Elo, rolling form, bookmaker odds (no leakage)         -> Predictions, Table, Season,
  -> train a blend of two models                               Ratings and Results tabs
  -> write predictions to JSON, archive them  ------------->
  -> goal model: likely scores (experimental, shadow)
  -> score archived predictions against real results
  -> league table, Elo history, season forecast
```

On GitHub Actions the new JSON arrives as a pull request, and merging it redeploys the site (see [Weekly routine](#weekly-routine)).

The JSON files in `web/data/` are the only link between the two halves. New projects plug in by adding a pipeline script, a JavaScript module that exports `render(container, data)`, and an entry in `web/data/projects.json`.

## The model

**Features (26)**, all computed using only information available before kickoff:

- Rolling averages over each team's previous 5 games: goals scored and conceded, shots, shots on target, shots conceded, and points
- Rest days since the last match
- An **Elo rating** for each team, calculated from the match results already downloaded (no extra data source). Every team enters at 1450 the first time it appears in the data, with K = 20 and a home advantage of 65 rating points. The rating used for a match is the one **before** that match is played. There is no margin-of-victory term and no regression to the mean between seasons, and a team that leaves the data keeps its last rating. These settings were fixed in advance, not tuned.
- Home-minus-away differences of the above
- The betting market's home, draw and away probabilities: football-data.co.uk's **pre-match** average odds (Bet365 if the average is missing), inverted and divided by their sum to remove the bookmaker margin. Closing odds are never used, because they are not known when the predictions are made. See `pipeline/odds.py`.

**Model (in production):** an equal-weight blend of logistic regression and a cautious XGBoost (shallow trees, few of them, with a minimum amount of data per leaf). In the calibration tables that `python -m pipeline.evaluate` prints, the blend is less overconfident than either logistic regression or the original XGBoost settings. The logistic regression member also learns from the ten seasons 2010/11 to 2019/20, with each match's weight halving every three years of age, and it gets its Elo and form features from that longer history. The cautious XGBoost member learns from 2020/21 onward only (`LOGIT_OLD_SEASONS` in `config.py`, adopted after a pre-registered test, see [Evaluation](#evaluation)). The home/draw/away percentages on the site come from this blend.

**Model history.** Every archived round records the name of the model that made it, and archived predictions are never rewritten when the model changes.

| Adopted | Model name in the tracker | What changed |
|---|---|---|
| 21 November 2026 | Blend | First tracked round (21-23 November), 20 features |
| Before the 27-29 November round | Blend + Elo | Elo ratings added |
| 19 December 2026 | Blend + Elo + odds | Pre-match bookmaker odds added as features |
| 22 December 2026 | Blend + Elo + odds (logistic regression from 2010/11 + cautious XGBoost) | Older seasons for the logistic regression member |

The last two changes each passed a pre-registered test (see [Evaluation](#evaluation)). They came three days apart, with no round predicted in between by the 19 December version.

**Goal model (experimental, shadow):** a Dixon-Coles model gives each team an attack and a defence strength, turns them into expected goals, and uses Poisson maths to get a probability for every scoreline. It adds a small correction for low scores (0-0, 1-0, 0-1, 1-1) and gives older matches less weight (half-life of one year). Its settings were fixed in advance, not tuned. The site shows its three likeliest scorelines and the expected goals for each match. The scoreline table is rescaled so its home/draw/away totals equal the production blend's probabilities, which keeps the scores consistent with the percentages. It is not part of the production blend: a 3-member blend (logistic regression, cautious XGBoost, Dixon-Coles) is recorded before every round in `data/history_shadow/` so it can be scored on live matches.

## Evaluation

Models are compared with an expanding-window test: the model trains on everything before a block of matches, predicts that block, and moves on, over 6 consecutive blocks. Features only look backward, so there is no peeking. Log loss is the main measure (lower is better), and "±" means 2 standard errors unless stated otherwise.

### Current model

All rows use the same **1,379 matches** (8 April 2023 to 21 December 2026).

| Model | Accuracy | Log loss |
|---|---|---|
| Baseline (historical home/draw/away rates) | 0.435 | 1.073 |
| Blend with Elo, no odds | 0.528 | 0.993 |
| Blend with Elo and odds | 0.525 | 0.982 |
| **Production: Elo, odds and older seasons for logistic regression** | **0.526** | **0.978** |
| Bookmakers, pre-match average odds | 0.538 | 0.972 |
| Bookmakers, Bet365 closing odds | 0.545 | 0.967 |

- Production beats the baseline by 0.095 (±0.021), and is better in all six blocks.
- It does not beat the bookmakers. It is behind the pre-match odds it learns from by 0.006 (±0.006), and behind the closing odds by 0.011 (±0.007). Closing odds also reflect late news such as line-ups.

To reproduce the rows, download the older seasons with `python -m pipeline.download --old`, then run `pipeline.evaluate` (baseline, and the blend with Elo and odds), `pipeline.odds_check` (no odds, and the pre-match market), `pipeline.logit_seasons_check` (production) and `scripts.experiments.check_odds` (closing odds), each with `python -m`. The test set grows as matches are played, so later runs will differ slightly. `evaluate.py` trains both members on the current seasons only, so it does not score the exact production model.

### Experiments

| Experiment | Blend log loss | Difference | Outcome |
|---|---|---|---|
| Elo ratings | 1.019 to 0.993 | -0.0264 ± 0.0123 | Adopted |
| Pre-match bookmaker odds as features | 0.9947 to 0.9822 | -0.0125 ± 0.0082 | Adopted |
| Older seasons, logistic regression only | 0.9816 to 0.9782 | -0.0034 ± 0.0029 | Adopted |
| Dixon-Coles as a third member | 0.994 to 0.986 | -0.0082 ± 0.0048 | Shadow model |
| 95% weight on the market | 0.9816 to 0.9725 | -0.0091 ± 0.0068 | Passed, not adopted by choice |
| Ten older seasons with time-decay, both members | 0.9947 to 0.9893 | -0.0054 ± 0.0057 | Not adopted |
| Five older seasons, no decay | | -0.0048 ± 0.0070 | Not adopted |
| Temperature scaling | | -0.0012 ± 0.0028 | Not adopted |
| Expected goals (xG) as features | 0.9947 to 1.0009 | +0.0062 ± 0.0063 | Not adopted |

The experiments ran at different times on test sets of 1,107 to 1,379 matches, and against whichever blend was in production then. Compare numbers within a row, not between rows. The details are recorded below as they stood when each test was run.

#### Adopted

- **Elo ratings.** Adding Elo improved the blend in all six blocks. On the earlier 1,319-match set, the blend went from 0.508 accuracy / 1.019 log loss without Elo to 0.532 / 0.993 with it, and a paired test gave -0.0264 ± 0.0123.
- **Pre-match bookmaker odds as features**, tested with `python -m pipeline.odds_check` under a rule written before the first run (adopt only if the blend gains more than 2 standard errors, is better in at least 4 of 6 blocks, and no block is worse by more than 0.01). Three features were added: the market's margin-free home, draw and away probabilities from the pre-match average odds. On the same 1,369 test matches as the xG test the blend improved from 0.9947 to 0.9822 log loss (-0.0125 ± 0.0082), better in all six blocks (-0.003 to -0.023), with accuracy 0.524 to 0.527. The rule passed, so odds are used in production (`USE_ODDS = True` in `config.py`). For information: the pre-match market on its own scored 0.9732, better than the blend with odds by 0.0090 ± 0.0073 (better in 4 of 6 blocks), so the model still does not beat the market it now learns from.
- **Older seasons for the logistic regression member only**, tested with `python -m pipeline.logit_seasons_check` (needs `python -m pipeline.download --old`) under the usual rule, written before the first run. The idea came from the ten-season test below, where logistic regression alone improved in all six blocks, so the member was chosen after seeing results on nearly the same test matches. In the challenger, only the logistic regression half trains on 2010/11 onward with a three-year half-life. The cautious XGBoost half is unchanged. On 1,379 test matches (April 2023 to 21 December 2026), the production blend with odds improved from 0.9816 to 0.9782 log loss (-0.0034 ± 0.0029), better in all six blocks (-0.0001 to -0.0099), with accuracy 0.525 to 0.526. The rule passed, so this is used in production. The gain is small, and because of how the member was chosen, the live tracker is the real test. For information: the member on its own improved by 0.0091 ± 0.0059; without decay the blend gained 0.0025 ± 0.0040 (4 of 6 blocks); with both members on the older seasons it gained 0.0045 ± 0.0043 (5 of 6). `evaluate.py` and the other experiments still train both members on the current seasons, so their figures stay comparable with earlier results.

#### Running as a shadow model

- **Dixon-Coles goal model** (rules written before the first run): alone it scored 0.989 against the blend's 0.994, a difference of -0.0044 ± 0.0134 that cannot be told from zero. Added as a third equal-weight member it improved the blend by 0.0082 (±0.0048), better in all six blocks including the last two. That met the pre-written rule, so the 3-member blend runs as a shadow model on live rounds. It does not replace the production blend yet, because the 1,329 test matches have already shaped other decisions.
- **Score predictions.** The rescaled scoreline tables gave an exact-score log loss of 3.022 against 3.104 for a Poisson baseline that uses league-average goals (-0.082 ± 0.032, better in all six blocks). The edge shrank to about zero in the last block (-0.001), so these predictions are labelled experimental. The single likeliest scoreline averaged a 12.9% probability and happened 9.8% of the time, which is why the site shows three scores and expected goals, not one predicted score.

#### Tested and not adopted

- **More weight on the market**, tested with `python -m pipeline.market_weight_check` (needs `python -m pipeline.download --old`) under a rule written before the first run. The production blend is mixed with the pre-match market's probabilities, using one weight chosen only on 2010/11 to 2019/20 (2,722 walk-forward matches) and then frozen. The chosen weight was 0.95 on the market. On 1,379 test matches (April 2023 to 21 December 2026) log loss improved from 0.9816 to 0.9725 (-0.0091 ± 0.0068), better in 5 of 6 blocks with the worst block at +0.004, so the statistical rule passed. But a 95% weight is almost the bookmakers' own prediction: against the market alone the mix scored the same (0.0000 ± 0.0004), so there is no sign that the model adds information the odds do not already have. **Decision (22 Dec 2026): not adopted.** Publishing what are essentially bookmaker probabilities would defeat the purpose of the project, so the model keeps making the predictions and the market is a benchmark beside it. The market was already known to beat the blend on most of these test matches, so only the weight, not the direction of the result, was chosen on unseen data.
- **Ten older seasons for both members.** Ten earlier seasons (2010/11 to 2019/20) with time-decay weights (half-life of three years, fixed in advance) improved the blend's log loss by 0.0054 ± 0.0057 over the same 1,369 test matches (better in 4 of 6 blocks). That falls just short of the pre-registered two-standard-error threshold, so it was not adopted. Logistic regression on its own gained 0.0087 ± 0.0072 (6 of 6 blocks), which led to the later test of older seasons for that member only (above). Run it with `python -m pipeline.download --old` and `python -m pipeline.seasons_check`.
- **Five older seasons.** Adding five earlier seasons (2015/16 to 2019/20) to the training data improved the blend's log loss by 0.0048 ± 0.0070, which cannot be distinguished from zero (only 3 of 6 blocks improved), so it was not adopted. The test matches were fixed in advance, and both setups trained only on earlier matches.
- **Expected goals (xG)**, tested with `python -m pipeline.xg_check` under a rule written before the first run (adopt only if the blend gains more than 2 standard errors and is better in at least 4 of 6 blocks). Six features were added: each side's average xG for and against over its previous 5 matches, and their differences. On 1,369 test matches (to 14 December 2026) the blend got slightly worse: 0.9947 to 1.0009 log loss (+0.0062 ± 0.0063), better in only 1 of 6 blocks, with accuracy 0.524 to 0.518. So xG is not used by the production model (`USE_XG = False` in `config.py`). xG only exists from December 2022, so the first ~1,000 training matches have none and the first blocks learn xG from very little data; the gap closed to about zero in the last three blocks. A side check on matches with xG found 5-match xG form more informative than 5-match goal form, but most of that is already captured by Elo. The xG data is still downloaded every week so the test can be repeated with more history.
- **Temperature scaling** (one-parameter softening of the blend's probabilities, fitted walk-forward) improved log loss by 0.0012 ± 0.0028 over 1,107 matches. That is not distinguishable from zero, so no calibration step was added.
- **Promoted-team fix.** A diagnostic (`python -m pipeline.promoted_check`) compared expected and actual points for newly arrived teams over 387 out-of-sample team-matches. They earned 0.10 fewer points per match than predicted (±0.11), which cannot be distinguished from zero, so no promoted-team fix was made.

#### November 2026 model comparison

This is the comparison behind the original choice of blend, on **1,329 matches** (April 2023 to 23 November 2026). It was run before odds and older seasons were added, so its figures should not be compared with the current table above.

| Model | Accuracy | Log loss (lower is better) |
|---|---|---|
| Baseline (historical home/draw/away rates) | 0.436 | 1.072 |
| Logistic regression, with Elo | 0.527 | 0.995 |
| XGBoost (original settings), with Elo | 0.515 | 1.026 |
| Cautious XGBoost, with Elo | 0.536 | 1.000 |
| **Blend, with Elo (production at the time)** | **0.529** | **0.994** |
| Dixon-Coles goal model alone | 0.524 | 0.989 |
| Blend + Dixon-Coles (3 members, shadow) | 0.529 | 0.986 |

- The blend beats the baseline in log loss by 0.078, with a 2-standard-error range of ±0.023.
- All four models with Elo beat the baseline clearly. The head-to-head tests in the next point show which of their differences are detectable and which are not.
- Head-to-head tests on the same 1,329 matches (paired, with a stricter 2.39-standard-error bar because three comparisons were made): the blend beats the cautious XGBoost alone (-0.0065 log loss, better in all six blocks) but cannot be distinguished from logistic regression alone (-0.0012 ± 0.0051, better in only 3 of 6 blocks). The two members pick the same winner in 93% of matches. The blend stayed in production because it was never significantly worse and because swapping models before live evidence exists would break the tracker's continuity.
- Benchmark against bookmakers (measurement only): Bet365 closing odds, with the margin normalised away, scored 0.964 log loss on the same 1,329 matches against the blend's 0.994 (difference -0.029 ± 0.011, better in all six blocks). The blend covers roughly 70% of the distance from the baseline (1.072) to the closing odds, but not all of it; the market also sees late news such as line-ups.
- Caveats noted at the time: the blend's edge over the baseline fell from 0.128 in the first block to 0.034 in the last. It predicted draws about 22% of the time on average against 24.5% actual (25.4% in blocks 2 to 6), and the 3-member blend narrowed that only slightly (22.6%). Predictions of 50-60% happened 48.5% of the time (334 matches).

### Honest caveats

- The production model's edge over the baseline has shrunk across the six blocks (0.134 in the first, 0.061 in the last). It is still positive, but six blocks cannot say whether that is noise, drift or stale features. The score predictions show the same pattern.
- It underpredicts draws slightly (22.8% predicted against 24.8% actual over the 1,379 matches). Temperature scaling cannot fix that. In the November comparison the 3-member blend only narrowed the gap a little.
- One calibration bucket is somewhat overconfident: outcomes given a 40-50% chance happened 40.5% of the time (400 cases, 44.8% predicted on average).
- Newly promoted teams start at an Elo of 1450 and have little history, so their predictions are less informed.
- The test matches have already shaped several decisions (which features and models to keep, and the goal model's rules were checked on them too). Only the live tracker is a fully clean test.
- A draw such as 1-1 can be the likeliest single score even when a win is likelier overall, because wins are spread across many different scores.
- Ten matches per round is far too few to judge a model. The live tracker needs dozens of rounds.

### Rules fixed in advance

**Draw rule (written 29 Nov 2026, before any Elo-blend round had been scored).** No draw-weight experiment before 380 live Elo-blend matches have been played. After that, only if the actual draw share differs from the average predicted draw chance by more than 2 standard errors (about 4.4 percentage points at 380 matches). The Results tab shows the predicted and actual draw shares for each model, with the number of matches.

**Promotion rule for the 3-member blend (written 30 Nov 2026, before any shadow round had been scored).** No promotion before 380 live matches have been scored for both the production blend and the shadow 3-member blend (the same sample size as the draw rule, about one season). Then promote only if the shadow blend's paired log-loss gain over production on those live matches is more than 2 standard errors, in the same direction for at least 3 of 4 roughly equal blocks (in date order). Promoting is a model change: the tracker starts a new model name from that date and nothing already archived is rewritten.

## Results tracker

The site shows the bookmakers' percentages (average pre-match odds, margin removed) beside each prediction, and the Results tab scores the model and the bookmakers on the same matches. The percentages are saved with each round's predictions from the first update after this was added; for earlier rounds the tracker uses the pre-match odds in football-data's results file, never the closing odds.

Each round's predictions are saved to `data/history/` **before kickoff** and frozen once the round's first match date arrives (the freeze is by date, not by clock time). After the matches, the **Results** tab scores them (correct or not, and log loss) against a baseline. Earlier rounds from before tracking began show real scores only, labelled "No predictions made", because predicting matches the model was trained on would be meaningless.

**Each match counts once.** If the weekly update runs again after a round has started, it saves the remaining matches as a second archive. The tracker still shows one round and scores each match on the last saved prediction made before its kickoff. Kickoff times come from football-data's results files and, until a result is in, from the FPL time saved with the prediction. A prediction saved after kickoff is never scored. `python -m pipeline.shadow_check` follows the same rule.

The goal model and the 3-member blend are recorded the same way in `data/history_shadow/`, frozen by date. They are not scored on the site yet; `python -m pipeline.shadow_check` scores them on played matches and applies the promotion rule above.

The first tracked round (21-23 November, made by the earlier 20-feature blend) went 4 of 10 correct, with a log loss of 1.070 against a baseline of 1.048. With ten matches the standard error is about ±0.155 in log loss, so this says nothing about the model either way.

## Season forecast

The **Season** tab projects the final league table. `pipeline/season.py` takes every home and away pairing of this season's 20 clubs that has not been played yet, gives each one scoreline probabilities from the Dixon-Coles goal model (fitted on all results so far), and plays out the rest of the season 20,000 times with a fixed random seed. Clubs are ranked by points, then goal difference, then goals scored (head-to-head is ignored). For each club the tab shows expected final points with the range that covers the middle 80% of simulations, a strip showing how often it finished in each position, and its chances of the title, a top-five finish (the Premier League's Champions League places) and relegation.

The goal model is used because the production blend's form features only exist for the next round, not for matches weeks away. Team strengths stay fixed for the rest of the season within each simulation, so the spread of outcomes is, if anything, slightly too narrow.

Every weekly run saves that week's projection to `web/data/season_history/projection_<date of the last result>.json` and lists it in `web/data/season_history/index.json`. The Season tab has a picker for any earlier week, and a Move column shows each club's change in projected position since the previous week. Run it on its own with `python -m pipeline.season` (add `--dry-run` to print without writing).

## Project structure

```
epl-hub/
├── .github/workflows/     # ci.yml (lint and tests), weekly-update.yml (scheduled update)
├── pipeline/              # Python: runs weekly
│   ├── config.py          # paths and settings
│   ├── download.py        # fetch results and fixtures
│   ├── fixtures_fpl.py    # next-gameweek fixtures from the FPL API
│   ├── odds.py            # pre-match bookmaker odds as margin-free probabilities
│   ├── xg.py              # expected goals per match (FPL data), saved to data/raw/xg_<season>.csv
│   ├── elo.py             # Elo ratings built from the results
│   ├── kickoffs.py        # kickoff times, to tell which predictions were saved before a match
│   ├── elo_history.py     # each club's rating after every match this season, for the Ratings tab
│   ├── features.py        # feature engineering
│   ├── models.py          # model definitions (one place for all of them)
│   ├── train.py           # train the blend, save it
│   ├── predict.py         # write next-matchweek predictions, archive them
│   ├── dixon_coles.py     # goal model: fit, scoreline tables, outcome probabilities
│   ├── scores.py          # score predictions for the site and the shadow archive
│   ├── shadow_check.py    # live scoring of the shadow models and the promotion rule (read-only)
│   ├── tracker.py         # score archived predictions against results
│   ├── evaluate.py        # expanding-window evaluation and calibration
│   ├── promoted_check.py  # experiment: promoted-team diagnostic
│   ├── xg_check.py        # experiment: rolling xG features (pre-registered)
│   ├── odds_check.py      # experiment: bookmaker odds as features (pre-registered)
│   ├── market_weight_check.py  # experiment: extra weight on the market (pre-registered)
│   ├── seasons_check.py   # experiment: ten older seasons with time-decay (pre-registered)
│   ├── logit_seasons_check.py  # experiment: older seasons for logistic regression only (pre-registered)
│   ├── calibrate_check.py # experiment: temperature scaling
│   ├── head_to_head.py    # experiment: paired tests between blend members
│   ├── dc_check.py        # experiment: Dixon-Coles (pre-registered)
│   ├── dc_reweight_check.py  # experiment: rescaled scoreline tables (pre-registered)
│   ├── league_table.py    # build the league table JSON (with last-five form)
│   ├── season.py          # simulate the rest of the season: projected final table, archived weekly
│   └── run_weekly.py      # one command that runs everything except scores.py
├── web/                   # JavaScript: the website
│   ├── index.html
│   ├── css/style.css
│   ├── js/                # main.js, api.js, teams.js (club codes and kit colours), pitch.js (the match drawn on a pitch), projects/ (one module per tab)
│   └── data/              # JSON written by Python, read by the site
├── data/
│   ├── history/           # archived pre-match predictions (committed)
│   ├── history_shadow/    # archived pre-match goal-model and 3-member-blend records (committed)
│   └── raw/               # downloaded CSVs (not committed)
├── models/                # trained models and evaluation output (not committed)
├── scripts/               # helpers, run as `python -m scripts.<name>` from the repo root
│   ├── compare_snapshot.py   # check the newest archive matches the site JSON
│   ├── show_predictions.py   # print the current predictions
│   ├── compare_eval.py       # compare evaluation.json with a saved baseline
│   └── experiments/       # one-off check_*.py experiments, kept for reference
├── tests/                 # pytest tests on small made-up match tables
├── docs/                  # README screenshot
├── requirements.txt       # exact versions the pipeline runs with
├── requirements-dev.txt   # the above plus pytest and ruff
└── ruff.toml              # lint and format settings
```

## Getting started

Requires Python 3.10 to 3.13. The pinned packages do not support 3.14 yet. CI and the weekly update run on 3.10.

```bash
git clone https://github.com/ishan9890/epl-hub.git
cd epl-hub
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
```

First run (downloads every season from 2010/11, trains, predicts):

```bash
python -m pipeline.run_weekly --all
python -m pipeline.scores
```

View the site locally:

```bash
cd web
python -m http.server 8000
```

Then open <http://localhost:8000>.

## Running the tests

The tests use small made-up match tables, so they need no downloaded data:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

Lint and format with [ruff](https://docs.astral.sh/ruff/) (settings in `ruff.toml`) before committing:

```bash
python -m ruff check --fix .
python -m ruff format .
```

GitHub Actions runs the same lint, format check and tests on every pull request and push to `main`, along with a check that every pipeline module imports, a syntax check of the site's JavaScript and a check that the JSON files directly in `web/data/` are valid.

## Weekly routine

### Automated

The [Weekly update](.github/workflows/weekly-update.yml) workflow runs every Tuesday and Friday at 06:00 UTC and again at 17:00 UTC (after football-data publishes the pre-match odds), and on demand from the Actions tab (**Run workflow**). On a fresh checkout it runs `pipeline.run_weekly --all`, `pipeline.scores` and `scripts.compare_snapshot`, then opens or refreshes a pull request from the `automation/weekly-update` branch. A run where only timestamps changed publishes nothing. Review the pull request with the checklist in its description and merge it before the next round's first kickoff; merging redeploys the site.

The workflow needs **Settings → Actions → General → Allow GitHub Actions to create and approve pull requests** turned on. CI does not start by itself on a pull request opened by the workflow: click **Approve workflows to run** on the pull request to start it. Also read the run log of the Weekly update workflow, which shows the fixtures, any unknown-team warnings and how many fixtures had odds.

### By hand

1. Wait until the previous round's results are in `data/raw/E0_<season>.csv` (usually a day or two after the last game). Check the played-match count for the season: it should have grown by 10 per round.
2. `python -m pipeline.download`, then `python -m pipeline.tracker` to score the finished round (it rewrites `web/data/tracker.json`, which step 3 regenerates anyway) and `python -m pipeline.shadow_check` to score the shadow models (read-only).
3. `python -m pipeline.run_weekly --skip-download`, before the next round's first kickoff.
4. `python -m pipeline.scores`, after step 3 (it reads the predictions that step 3 wrote). Use `--dry-run` to preview without writing.
5. Check the printed fixtures (about 10 matches, no unknown-team warnings). Confirm that the new archive in `data/history/` matches `web/data/match_predictor.json` (`python -m scripts.compare_snapshot`) and that older archive files are not modified (`git status`).
6. Commit and push the updated `web/data/` (including `season_history/`), `data/history/` and `data/history_shadow/` files before the next round's first kickoff. The static site redeploys automatically.

Useful flag: `--skip-download` reuses the CSVs already in `data/raw/`. To re-check the model after changing features or settings, run `python -m pipeline.evaluate`. If `run_weekly` is re-run, run `scores.py` again: the site only shows scores whose timestamp matches the predictions on screen.

## Data sources

- Match results and statistics: [football-data.co.uk](https://www.football-data.co.uk), from 2010/11 onward (seasons before 2020/21 are used only by the logistic regression member and by experiments; a weekly run downloads them once if they are missing)
- Bookmaker odds, from the same football-data.co.uk files: pre-match average odds as model features (from `E0_<season>.csv` for played matches and `fixtures.csv` for upcoming ones), and closing odds only for the benchmark above. football-data publishes pre-match odds on Tuesday and Friday afternoons; a fixture without odds yet is predicted by a copy of the blend trained without them, and the run log says how many fixtures had odds
- Upcoming fixtures: the Fantasy Premier League API (unofficial and undocumented, so it may change without notice)
- Expected goals (xG): the Opta xG that FPL publishes for every player, summed per team and match. Finished seasons come from the community archive at [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League); the current season comes from the FPL API. Available from gameweek 16 of 2022/23. Understat blocks scripted downloads and FBref no longer has xG, so neither is used. Downloaded every week but not yet a model input (see Evaluation)
- Elo ratings and the goal model: calculated in this project from the match results
- Typeface: Archivo, loaded from Google Fonts

Raw data is not stored in this repository; the pipeline downloads it.

## Roadmap

- [x] Results tracker with archived pre-match predictions
- [x] Expanding-window evaluation with calibration tables
- [x] Blend of logistic regression and cautious XGBoost
- [x] Elo ratings built from the results
- [x] Bookmaker odds as a benchmark
- [x] Pre-match bookmaker odds as features (pre-registered test passed, see Evaluation)
- [x] Older seasons (2010/11 onward, time-decayed) for the logistic regression member (pre-registered test passed, see Evaluation)
- [x] Tested leaning on the market: the rule passed, but with 95% of the weight on the odds, so it was not adopted (see Evaluation)
- [x] Site redesign with team colours
- [x] League table form guide and a redesigned Results tab
- [x] Dixon-Coles goal model, run as a shadow model, with experimental score predictions on the site
- [x] Tested and not adopted (no detectable gain): temperature scaling, five more seasons of history, ten more seasons with time-decay, a promoted-team fix
- [x] Script to score the shadow 3-member blend and the score predictions on live rounds (`shadow_check.py`); not yet shown on the site
- [x] Season forecast: projected final table, archived every week
- [ ] Decide whether to promote the 3-member blend (rule written, see above)
- [x] xG data, downloaded weekly; tested as a feature and not adopted yet (see Evaluation)
- [ ] Revisit the draw underprediction only under the draw rule above
- [x] Elo charts: a Ratings tab with every club's rating through the season
- [x] Site redesign: each match drawn on a pitch, a dark theme and a bottom tab bar on phones

## License

MIT. See [LICENSE](LICENSE).