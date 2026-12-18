# stagtrace-tuner

The client for a Stagtrace optimisation server. The training runs on the caller's machines; the server decides which
hyperparameter configurations to try, how long to train each one and where to evaluate it, and at the end
names the best model. This package is the small piece of code a training script uses to talk to the
server. **Standard library only**: it cannot conflict with the versions a training stack pins.

**Contents**

1. [Install](#1-install)
2. [Connect and check](#2-connect-and-check)
3. [A first quality-mode study](#3-a-first-quality-mode-study) — the driver, step by step
4. [Thresholds: a goal and a minimum per metric](#4-thresholds-a-goal-and-a-minimum-per-metric)
5. [Running, watching, resuming, continuing](#5-running-watching-resuming-continuing)
6. [Reading the result](#6-reading-the-result)
7. [When something goes wrong](#7-when-something-goes-wrong)
8. [Reference](#8-reference)
9. [Cost mode](#9-cost-mode-the-cheapest-configuration-that-reaches-a-threshold) — the other kind of problem

## 1. Install

```bash
pip install "stagtrace-tuner @ git+https://github.com/0x417/stagtrace-tuner-client.git"
python -c "from stagtrace import tuner; print(tuner.__version__)"
```

Python 3.10 or later; no credential is needed to install. `pip` installs only the module.

To update an installed client, run the install command again and check the printed version (every release
has its own). `pip install --force-reinstall "stagtrace-tuner @ git+https://github.com/0x417/stagtrace-tuner-client.git"` replaces the installed
client in any case.

The examples are in the repository, so clone it as well:

```bash
git clone https://github.com/0x417/stagtrace-tuner-client.git
cd stagtrace-tuner-client
```

(`src/stagtrace/tuner/wire.py` is one self-contained file and may also be copied into a project as it is.)

## 2. Connect and check

The operator of the server provides two things: its address and an API key.

```bash
export STAGTRACE_SERVER=https://<the server address>
export STAGTRACE_API_KEY=<the api key>
python -m stagtrace.tuner.wire --check
```

`--check` confirms that the server answers and accepts the key, and lists what this key may run. A study is
opened on a **template**: the server holds only the search method; the caller states everything about the
task, including its name and the hyperparameters to search. The template for the best model within a budget
is `quality`:

```text
  quality                  judged on 'target'   the caller may set ['space', 'name', 'budget', 'constraints', 'dataset_tokens', ...]
                           quality mode with several metrics; no budget registered: pass budget and tokens_per_run
```

If `--check` fails, see [section 7](#7-when-something-goes-wrong).

## 3. A first quality-mode study

A **quality-mode** problem asks: what is the best model this training budget can buy? The caller describes the
task and the quality measure; the server runs the search.

**How the search works, in one paragraph.** Many configurations are first trained briefly and compared on
the training loss (the *screen*). The few best (the *finalists*) are then trained much further, up to a
complete training, and evaluated on the caller's metrics at the checkpoints the server chooses. The model
delivered at the end is the best *evaluated* checkpoint that meets the thresholds.

### 3.1 The task's numbers

The file `examples/saturation_driver.py` is a complete driver. Its settings, quoted from the file:

```python
NAME  = "example study"             # any name: shown in progress and in the server's record

# The hyperparameters to search: (type, low, high, log scale). The training below must accept every one.
SPACE = {
    "learning_rate":    ("float", 1e-5, 3e-3, True),
    "weight_decay":     ("float", 1e-4, 1e-1, True),
    "batch_size":       ("int",   4, 64, True),
    "warmup_frac":      ("float", 0.0, 0.15, False),
    "beta1":            ("float", 0.8, 0.98, False),
    "beta2":            ("float", 0.95, 0.999, False),
    "epsilon":          ("float", 1e-9, 1e-6, True),
    "dropout":          ("float", 0.0, 0.15, False),
    "lora_r":           ("int",   8, 128, True),
    "lora_alpha_ratio": ("float", 0.5, 4.0, False),
    "use_rslora":       ("int",   0, 1, False),
}

# Sizes, in training tokens. A COMPLETE TRAINING is EPOCHS passes over the data. A STANDARD RUN is the much
# shorter unit in which configurations are first compared: about 2 % of BUDGET, never above 1/34 of it.
DATASET_TOKENS = 40_000_000         # one pass over the training data
EPOCHS         = 3                  # passes of a complete training (120M tokens here)
TOKENS_PER_RUN = 5_000_000          # a standard run
BUDGET         = 240_000_000        # training tokens for the whole search: two complete trainings
EVAL_BUDGET    = 40                 # how many times the metrics may be evaluated, in total

# What "best" means: a weighted mix of metrics to maximise, and thresholds on other metrics. At or above
# "goal" nothing is deducted; between "goal" and "min" a checkpoint is accepted with a deduction from the
# target; below "min" it is never delivered.
TARGET      = {"accuracy": 0.6, "f1": 0.4}
CONSTRAINTS = {"valid_output": {"goal": 0.97, "min": 0.93},
               "consistency":  {"goal": 0.95, "min": 0.90}}

if not SERVER:
    raise SystemExit("Set STAGTRACE_SERVER to the server address (and STAGTRACE_API_KEY to the key).")
COMPLETE = EPOCHS * DATASET_TOKENS
RUNS = Path(os.environ.get("RUNS_DIR", "runs"))       # where training states and evaluated checkpoints go


# =============================================================================================================
# 2. OPEN THE STUDY
# =============================================================================================================

study = tuner.connect(
    "quality",                      # the template: the best model within a budget, several metrics
    server=SERVER, api_key=API_KEY,
    name=NAME, space=SPACE,
    seed=None if RESUME else SEED,  # a resumed study keeps the seed it was opened with
    resume=RESUME,
    tokens_per_run=TOKENS_PER_RUN, budget=BUDGET, dataset_tokens=DATASET_TOKENS, epochs=EPOCHS,
    eval_budget=EVAL_BUDGET,
    target_weights=TARGET, target_direction="maximize", constraints=CONSTRAINTS,
)
```

| setting | what it is |
|---|---|
| `"quality"` | The template: the best model within a budget, judged by several metrics. |
| `name` | Any name for the study. It appears in progress output and in the server's record; the study itself is addressed by its `study_id`. |
| `space` | The hyperparameters to search, each `(type, low, high, log scale)`: `"float"` or `"int"`, or `("cat", [choices])` for a fixed set. Names are free; the trainer must accept every one. |
| `dataset_tokens`, `epochs` | One pass over the training data, in tokens, and how many passes a **complete training** makes. A complete training (`epochs * dataset_tokens`) is the longest any configuration trains. |
| `tokens_per_run` | A **standard run**: the short unit in which configurations are screened (they are compared after 1/8, 1/4, 1/2, 1 and 2 standard runs). Keep it at about **2 % of `budget`** (5M for a 240M budget). Anywhere from about 0.5 % to 2.5 % of the budget gives the same result; above 1/34 of the budget the screen shrinks to a few configurations and the search gets clearly worse. |
| `budget` | Training tokens for the whole search. Two complete trainings is a good start; a finished study can be continued with more. |
| `eval_budget` | How many times the metrics may be evaluated in total. About 40 to 45 for two complete trainings. Evaluations are placed by the server where they decide most. |
| `target_weights` | The quality measure to maximise: a weighted mix of reported metrics. Weights are used as given (they need not sum to 1). For one metric, use `target_key="<name>"` instead. |
| `target_direction` | `"maximize"` for scores, `"minimize"` for losses. |
| `constraints` | Thresholds on other metrics: [section 4](#4-thresholds-a-goal-and-a-minimum-per-metric). |
| `seed` | Makes the study reproducible. |

Metric names are free: they are the names used in `trial.report(...)`.

### 3.2 The driver loop

The training function, quoted from `examples/saturation_driver.py`:

```python
def objective(trial):
    # The configuration to train: one value per hyperparameter of SPACE.
    cfg = {}
    for name, spec in study.space.items():
        if spec[0] == "float":
            cfg[name] = trial.suggest_float(name, spec[1], spec[2], log=bool(spec[3]))
        elif spec[0] == "int":
            cfg[name] = trial.suggest_int(name, int(spec[1]), int(spec[2]), log=bool(spec[3]))
        else:
            cfg[name] = trial.suggest_categorical(name, list(spec[1]))

    model = load_state(trial.number) or new_model(cfg)            # continue where this configuration stopped
    cheap = None
    for ckpt, tokens_target, kind in trial.plan():               # the work orders, one at a time
        tokens = train_to(model, tokens_target)                   # tokens_target is cumulative
        save_state(model, trial.number)                           # save BEFORE evaluating and reporting
        cheap = evaluate_cheap(model)                             # the validation loss, at every checkpoint

        metrics = {}
        if study.needs_judged_metric(ckpt):                       # only where the server asks for them
            metrics = evaluate_metrics(model)                     # the target metrics AND the constrained ones
            keep_checkpoint(trial.number, ckpt)                   # keep a copy: it may be the delivered model

        trial.report(cheap, step=ckpt, tokens=tokens, **metrics)
        if not trial.instruct():                                  # the server says whether to go on
            break
    return cheap
```

What each piece does:

- **`study.space`** lists the hyperparameters of the problem with their ranges. Ask for every one of them,
  once per session (a missing or unknown name is refused).
- **`trial.plan()`** yields the work orders of a session, one at a time: `(checkpoint, tokens_target,
  kind)`. `tokens_target` is **cumulative**: the total this configuration should have trained when it
  reports. A configuration is often paused and continued in a later session; load its saved state and
  train only the difference. `kind` is always `"train"` (train, then report) unless the
  optional second look is switched on (section 8).
- **Train at a constant learning rate.** A configuration may be continued further than first planned, so a
  schedule that decays towards a fixed end cannot be used. A short warm-up is fine.
- **The cheap signal at every checkpoint**: report the validation loss each time (`trial.report(loss, ...)`).
  The early decisions are made on it.
- **The metrics only where `study.needs_judged_metric(ckpt)` is true**: then evaluate and report ALL of
  them, the target metrics and the constrained ones, in the same `trial.report(...)` as keyword arguments.
- **`tokens=`**: the number of tokens this configuration has actually trained in total.
- **Save first, then report.** Write the training state (and, at an evaluated checkpoint, a copy of the
  model) *before* `trial.report(...)`. The server may deliver any checkpoint it has a reading for, so it
  must exist on disk.
- **Keep a copy of every evaluated checkpoint**, and every training state, until it is certain that the study
  will not be continued. The delivered model is one of the evaluated checkpoints and need not be the
  last one of its configuration.
- **`trial.instruct()`** after each report says whether to go on; falsy ends the session.

Replace the stubs at the bottom of the file (`train_to`, `evaluate_cheap`, `evaluate_metrics`, and the
state helpers) with the real training and evaluation, then run it:

```bash
python examples/saturation_driver.py
```

As shipped, with stubs that train nothing, it runs a whole study in seconds: a good first test.

**If an evaluation fails** (a timeout, a lost worker): retry it. If it still fails, let the error stop the
driver and start it again with `resume` (section 5); the same order is issued again and nothing is lost.
Do not report the checkpoint without its metrics: a missing metric counts as a failed evaluation and
drops that configuration.

## 4. Thresholds: a goal and a minimum per metric

Each constrained metric has a **goal** (the soft threshold) and a **min** (the hard one: the least that is still
accepted):

```python
constraints={"valid_output": {"goal": 0.97, "min": 0.93},
             "consistency":  {"goal": 0.95, "min": 0.90}}
```

| the metric at a checkpoint | what happens |
|---|---|
| at or above the goal | nothing |
| between goal and min | **accepted**, with a deduction from the target: one point of target per point of shortfall |
| below min | **not delivered** (unless no checkpoint at all is acceptable) |

Example with goal 95 % and min 90 %: at 93 % the checkpoint is accepted and its target counts 2 points
less; at 80 % it is out. Deductions of several metrics add up. With only `{"min": 0.97}` the hard limit is
also the goal. For a metric that must stay low, use `{"goal": 0.02, "max": 0.05}` (accepted up to 0.05).

**Noise.** A metric read on a sample of documents is noisy (about one point on 100 documents, for rates
near 99 %). A checkpoint therefore counts as safely above the minimums only when a neighbouring evaluated
checkpoint of the same configuration is too; such *confirmed* checkpoints are delivered first. For
thresholds close to 100 %, more validation documents make the decision more reliable.

## 5. Running, watching, resuming, continuing

**Print and keep the `study_id`** (the example prints it first). Everything below uses it.

**Watching.** From any shell, with the same API key:

```bash
python -m stagtrace.tuner.wire --progress <study_id>
```

```text
study e67bcf00b8f5460d  running  phase deepen  tokens 143.8M of 240.0M  evaluations 25 of 40  configurations 24
at most 0.0 h left at this session's pace (0.0 h so far); last request from the driver 0 s ago
objective: maximise 0.6*accuracy + 0.4*f1 subject to valid_output >= 0.97 (min 0.93), consistency >= 0.95 (min 0.9)
  trial 0   training, rising, 33.75M tokens   2.5M: 0.048*   5M: 0.092*   10M: 0.170*   15M: 0.236*   22.5M: 0.317*   33.75M: 0.405
  trial 20  training, rising, 33.75M tokens   2.5M: 0.049*   5M: 0.095*   10M: 0.175*   15M: 0.243*   22.5M: 0.326*   33.75M: 0.417
  trial 5   cut_in_screen, 2.5M tokens   2.5M: 0.051*
  ... and 21 more configuration(s)
best so far: trial 20 at checkpoint 8 (33.75M tokens), target 0.417 (cautious estimate 0.415), accepted; its curve: budget_ended
```

`phase` is `screen`, `deepen` (training the finalists) or `done`. A value with `*` is a checkpoint with a
metric below its minimum. `running` means "not finished"; whether a driver is still attached shows in "last
request from the driver". Reading progress changes nothing. (The output above is from
`examples/saturation_driver.py`, whose stubs train in no time; some lines left out.)

**Long training steps are fine.** While `optimize` runs, the client tells the server every few minutes
that the driver is alive, so a step that trains for many hours is not cut off.

**Resuming after an interruption** (the training machine crashed, the driver was stopped, the server
was restarted): connect again with `resume=<study_id>` and every other argument exactly as before. In the
example: `STAGTRACE_RESUME=<study_id> python examples/saturation_driver.py`. The order that was in flight
is issued again; nothing already reported is repeated. If the saved state is already at that order's
target (the driver died after saving), do not train: evaluate and report.

A short server restart or network outage needs no action: the client retries for up to 30 minutes
and reattaches to the study by itself.

**Continuing a finished study with a larger budget.** Resume it with a larger `budget` and, if wanted, a
larger `eval_budget` (only these two may change, and only upwards). The study continues from where it
stood, training its finalists on from their saved states:

```python
more = dict(TASK, budget=480_000_000, eval_budget=80)      # TASK: the arguments of the first call
study = tuner.connect(PROBLEM, resume=study_id, **more)
```

`ended_because` in the result says which budget ran out first (section 6).

## 6. Reading the result

After `study.optimize(objective)` returns, `study.recommendation` holds `params` (the configuration) and
`readout`. `examples/saturation_driver.py` prints all of this. The fields that matter:

| field | meaning |
|---|---|
| `trial_number`, `ckpt`, `tokens` | **The model to use**: this configuration's evaluated checkpoint, at this many tokens. The copy kept of it is the result. |
| `metric_<name>` | Every metric as read at that checkpoint. |
| `judged` | The target (the weighted mix) as read once at that checkpoint. |
| `smoothed` | The target fitted along the configuration's curve at that checkpoint: less noisy than `judged`. It is still somewhat optimistic, because the delivered checkpoint is the best of many (by about half of one reading's noise). |
| `cautious` | `smoothed` less one standard error. The delivery is decided by it. **It is not a lower bound**: a fresh evaluation on other documents comes out below it in roughly two cases out of five. |
| `feasible` | No metric below its minimum. |
| `confirmed` | A neighbouring evaluated checkpoint of the same configuration is above the minimums too. |
| `meets_goals` | Every metric at or above its goal. |
| `deduction` | How much the metrics between goal and minimum took off the target. |
| `saturation`, `still_rising` | Where the delivered configuration's curve ended: `saturated` (no longer rising), `at_cap` (trained a complete training), `budget_ended` (still training when the budget ran out), `plateau` (still training when a plateau ended the study, with `stop_on_plateau`). |
| `evals` / `max_evals` | Evaluations used and allowed. |
| `spent` / `budget` | Training used and allowed, **in standard runs** (multiply by `tokens_per_run` for tokens). |
| `ended_because`, `ended_note` | Which limit ended the study: `budget`, `evaluations`, `plan complete` (nothing was worth training further), `plateau` (with `stop_on_plateau`: the target stopped rising) or `stopped` (an error; see `reason`). To go on, resume with more of that budget. |

**Which number to quote.** `smoothed` is the best single estimate of the delivered model's quality,
`judged` is the one that is easiest to check, `cautious` is the careful one. None is a guarantee; for a
reliable figure, evaluate the delivered model on documents the study did not see.

**Why a checkpoint with a higher reading was not chosen.** One reading is noisy, and the highest of many
readings is mostly the luckiest. The delivery therefore ranks checkpoints by `cautious` (fitted along each
curve) rather than by the single reading, and takes confirmed checkpoints before unconfirmed ones (rule in
section 8). `tuner.progress(study_id)` lists every evaluated checkpoint with all its metrics, enough to
retrace the choice.

## 7. When something goes wrong

| message or symptom | what it means | what to do |
|---|---|---|
| `401` / `missing or wrong API key` | The key is missing or wrong. | Check `STAGTRACE_API_KEY`. |
| `cannot reach the optimisation server` (at the start) | The address is wrong or the server is down. | Check `STAGTRACE_SERVER`; ask the operator. |
| A refusal naming an argument, e.g. `does not let the client set ...` or `the client must pass ['budget', 'tokens_per_run']` | That argument is not allowed or is missing for this problem. | Change that argument; `--check` lists what the problem takes. |
| `a complete training ... is shorter than the deepest screening step` | `tokens_per_run` is too large for the complete training. | Use a smaller `tokens_per_run` (about 2 % of `budget`). |
| `budget ... cannot fund a screen` | The budget is too small for even the smallest search. | Raise `budget`, or lower `tokens_per_run`. |
| `these settings differ from study ...` on resume | An argument differs from the first call. | Pass exactly the first call's arguments (only `budget` and `eval_budget` may grow). |
| `this study was resumed by another client` | Another driver now runs this study; `study.lost` is set. | Stop this driver. Never run two drivers on one study. |
| `never received its target metric` / `no target readings received` | The metrics were not reported under the names of `target_weights` / `target_key`. | Report them under exactly those names, at the checkpoints where `needs_judged_metric` is true. |
| `429` / `... studies are open on this server` | The server's limit on open studies is reached. | Resume the existing study instead of opening a new one. |
| `WARNING: the server cannot write this study's record` | The server cannot save the study's record (its disk may be full). | The study goes on; tell the server's operator at once. |
| An evaluation in the driver fails | — | Retry it; if it still fails, let the driver stop and resume (section 3.2). |
| The driver crashed or was stopped | The study waits on the server. | Resume (section 5). |

## 8. Reference

### All `connect` arguments

The first argument of `connect` is a template (`"quality"`) or the id of a problem the server's operator
registered with its own search space. The table covers both; the `quality` template is the right-hand column.

| argument | cost mode | quality mode, one metric | quality mode, several metrics (`quality`) |
|---|---|---|---|
| `space` | refused | refused | **required** (template) |
| `name` | refused | refused | optional (template) |
| `tokens_per_run`, `budget` | required, unless the problem registers a budget | same | **required** |
| `dataset_tokens`, `epochs` | refused | refused (registered) | **required** |
| `eval_budget` | refused | refused | **state it** |
| `target_weights` *or* `target_key` | `target_key` optional; `target_weights` refused | same | **state one** |
| `target_direction` | optional; required with `target` | same | **state it** |
| `target` | optional; needs `target_key` and `target_direction` | same; only reported back | optional; only with `target_key` |
| `constraints` | refused | refused | optional |
| `second_look` | refused | refused | optional; needs `eval_budget` |
| `stop_on_plateau` | refused | refused | optional (off by default) |
| `noise_aware_delivery` | refused | refused | optional (off by default); needs `per_doc=` in every evaluated report |
| `eval_at` | optional | accepted, not used | accepted, not used |
| `seed` | optional | optional | optional |
| `resume` | refused | optional | optional |
| `server`, `api_key`, `timeout` | optional | optional | optional |

"State it": the server does not refuse a study without it but falls back to the problem's defaults, which
are not the caller's metrics. Always state these.

`study.objective` shows the objective in force, e.g. `maximise 0.6*accuracy + 0.4*f1 subject to
...`. (`study.target_key` shows only the problem's default name under
`target_weights`.)

### Terms

| term | meaning |
|---|---|
| **template** | The search method a study runs on, held by the server (`quality`). The caller supplies the rest. |
| **problem** | A registered definition with its own search space (used for cost mode). |
| **study** | One search, opened with `connect`. Identified by `study_id`. |
| **standard run** | `tokens_per_run` tokens. In quality mode the screening unit; in cost mode one complete training. |
| **complete training** | `epochs * dataset_tokens` tokens (quality mode): the longest one configuration trains. |
| **checkpoint** | A depth at which training pauses and reports; `study.ladder` lists them, in standard runs. |
| **cheap signal** | The value reported at every checkpoint, normally the validation loss. |
| **metrics, judged metric** | The expensive quality measures, evaluated only where the server asks. |
| **work order, session** | An order is one item of `trial.plan()`. A session is one call of the training function for one configuration; a configuration may get several sessions. |
| **screen, finalists** | Many configurations trained briefly and compared; the best few, trained further. |

### Sizes and budgets in detail

- How many configurations are screened depends on `tokens_per_run`: with a 120M complete training and a
  240M budget, 2.5M screens 64 configurations, 5M screens 24, 7M only 8 and 8M or more only 3.
  `study.progress()["study"]["width"]` shows the number right after `connect`.
- The smallest possible search costs 2.375 standard runs when the budget is below one complete training,
  4.125 from one to below 1.5 complete trainings, and 6 from 1.5 on. A smaller budget is refused.
- `budget` counts training tokens only; `eval_budget` counts evaluations. The study ends when either is used
  up, or when nothing is worth training further.
- In the result, `spent` and `budget` are in standard runs; in `progress`, `spent_tokens` and
  `budget_tokens` are in tokens. `study.spent_cost` / `study.budget_cost` are in tokens, `study.spent` in
  standard runs.

### Which checkpoint is delivered

For every evaluated checkpoint a straight line is fitted through its reading and the two nearest evaluated
checkpoints of the same configuration, and read off there (`smoothed`); one standard error is taken off
(`cautious`), and the deduction of any metric between goal and minimum. Then, in this order:

1. *accepted and confirmed*: no metric below its minimum, and the same holds for a neighbouring evaluated
   checkpoint of the same configuration;
2. *accepted* on its own reading only;
3. *below a minimum*, only if nothing else exists.

A higher group always wins; within a group, the highest `cautious` less the deduction.

### Per-document scores (optional)

An evaluated reading may carry the score of every evaluated document:

```python
trial.report(loss, step=ckpt, tokens=tokens,
             per_doc={"accuracy": [0.0, 1.0, 1.0, ...], "valid_output": [1.0, 1.0, 0.0, ...]},   # one number per document
             doc_set="validation_a", **metrics)
```

Always list the documents in the same order; `doc_set` is any name for that set. The server records them;
the search does not use them, and with `noise_aware_delivery` (below) they also inform which checkpoint is
delivered. They show afterwards how much of the difference between two readings comes from the choice of
documents and how much from the model. Limits: 16 metrics, 2000
documents each; beyond that, or with a value that is not a number, they are not recorded and the client
prints a note. The reading itself always counts.

### Second look (optional)

With `second_look=2`, two evaluations of `eval_budget` are kept back; at the end the two best checkpoints
are evaluated once more **on other documents** and the better average of both readings is delivered. Those
orders arrive from `plan()` with kind `"eval_at"`: load the copy kept at that checkpoint, evaluate it on the
second set of documents, report, do not train. Use it only with a second validation set.

### Stop on a plateau (optional)

With `stop_on_plateau=True` the study ends before its budget is spent once the server detects that the target
has saturated, that is, that more training is not expected to improve the result. The rest of the budget is left
unspent and `ended_because` reads `plateau`. Where the readings do not allow that call, the study runs on as
usual. Without the option the study always uses its whole budget, which now and then finds something better on a
task that has not really levelled off.

The detection needs a budget of about one and a half complete trainings or more. Resuming with a larger budget
lets a stopped study go on.

### Noise-aware delivery (optional)

With `noise_aware_delivery=True`, and per-document scores of the target metrics sent with every evaluated report
(`per_doc=`, below), the server takes the measured noise of the evaluation into account when it chooses the
checkpoint to deliver, which makes that choice more reliable where single evaluations are noisy. Training is
unchanged; only the choice of the delivered checkpoint is. Without per-document scores the option changes
nothing.

### `study.lost` and two drivers

`study.lost` is `None` while this driver runs the study. It becomes a message when another driver has
resumed the study or the study stopped on the server (checked every five minutes, and on a call refused
for that reason); from then on every call is refused. A long training loop can check it between steps and stop.

### Refusals from an older server

An older server names settings by its internal names: `total_budget` = `budget`, `full_run` /
`full_run_cost` = `tokens_per_run`, `max_evals` = `eval_budget`, `epoch_tokens` = `dataset_tokens`,
`max_epochs` = `epochs`, `target_rungs` = `eval_at`; `min_width` is not a client setting.

### All result fields

Besides the fields of section 6: `reason` (`plan complete` or why the study stopped), `noise_sd` (the noise
of one reading as the study estimates it), `trained_tokens`, `clears_target` (only with `target`),
`second_look`, `metric2_<name>`, `judged_second`, `judged_mean` (only with a second look),
`earlier_trial_number` / `earlier_ckpt` / `earlier_tokens` (single-metric problems only), and diagnostic fields that are safe to ignore (`utility`, `depth`, `width`, `rounds`,
`stopped`, `feasible_checkpoints`, `missing_judged`, `slack`, `mode`, `objective`). `final` beside `readout` is false while the study still
runs.

## 9. Cost mode: the cheapest configuration that reaches a threshold

A **cost-mode** problem asks for the configuration that reaches an acceptance threshold on one metric
with the least training. The loop is the same; the differences: `tokens_per_run` is one complete
training, `budget` covers screening *and* training the recommended configuration to full length, `target`
is the threshold, and `eval_at` says where the metric is produced. The examples:

```bash
python examples/integration_test.py     # each step of the protocol, asserted
python examples/smoke_client.py         # opens a study and prints the recommendation
python examples/driver.py               # a minimal cost-mode driver (needs STAGTRACE_PROBLEM, STAGTRACE_SEED)
```

## The driver

The cost-mode driver, quoted from `examples/driver.py`:

```python
from stagtrace import tuner

TOKENS_PER_RUN = 20_000_000          # one standard run, in tokens. In cost mode: one complete training

# The arguments describe the task, its cost and its acceptance threshold; none changes how the search works.
study = tuner.connect(
    PROBLEM,
    server=SERVER,
    api_key=API_KEY,
    seed=SEED,                       # one seed per repetition; a repetition is then reproducible
    tokens_per_run=TOKENS_PER_RUN,   # the unit the checkpoints are fractions of
    budget=3 * TOKENS_PER_RUN,       # tokens for the whole search: screening AND training the
                                     #   recommended configuration to full length
    target_key="score",              # WHICH reported metric is judged: its name in trial.report(...)
    target=0.47,                     # acceptance threshold on that metric
    target_direction="maximize",     # required with target: is a HIGHER value better, or a LOWER one
                                     #   ("minimize", a loss)
    eval_at=(0.5, 1.0),              # where the judged metric is produced, as FRACTIONS of one standard
                                     #   run: halfway, and at the end. Omitted: the registered schedule
)

def objective(trial):
    # One suggest_* call per hyperparameter the problem declares (`study.space` lists them), and every
    # one: a session that leaves one unread is refused, as is a name the problem does not declare.
    cfg = {
        "learning_rate":    trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        "weight_decay":     trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "batch_size":       trial.suggest_int("batch_size", 4, 64, log=True),
        "warmup_frac":      trial.suggest_float("warmup_frac", 0.0, 0.15),
        "beta1":            trial.suggest_float("beta1", 0.8, 0.98),
        "beta2":            trial.suggest_float("beta2", 0.95, 0.999),
        "epsilon":          trial.suggest_float("epsilon", 1e-9, 1e-6, log=True),
        "dropout":          trial.suggest_float("dropout", 0.0, 0.15),
        "lora_r":           trial.suggest_int("lora_r", 8, 128, log=True),
        "lora_alpha_ratio": trial.suggest_float("lora_alpha_ratio", 0.5, 4.0),
        "use_rslora":       trial.suggest_int("use_rslora", 0, 1),
    }

    # Saved state is named by run_id here; `load_state` ignores state that another study wrote.
    model = load_state(study.run_id, trial.number) or new_model(cfg)  # resume a prior session
    ce = None

    for ckpt, tokens_target, kind in trial.plan():
        if kind == "eval_at":                        # evaluate-only order; not issued to this study
            continue

        tokens = train_to(model, tokens_target)      # cumulative target; resume, never restart
        ce = evaluate_cheap(model)                   # validation loss, at every checkpoint

        signals = {}
        if study.needs_judged_metric(ckpt):          # only where the schedule calls for it
            signals[study.target_key] = evaluate_judged(model)

        # Persist BEFORE reporting: the server counts a reported segment as trained, so after a
        # crash between report and save it would be trained a second time, unaccounted.
        save_state(model, study.run_id, trial.number)
        trial.report(ce, step=ckpt, tokens=tokens, **signals)

        if not trial.instruct():
            break

    if trial.instruct().discard:                     # dropped for good: stored state may be released
        drop_state(study.run_id, trial.number)       # otherwise it is kept, for a later resume
    return ce

if __name__ == "__main__":
    print(f"{study.description}\n  budget {study.budget_cost:,.0f} tokens"
          f"   judged on {study.target_key!r}   evaluated at {study.eval_at}")
    study.optimize(objective)
    best = study.recommendation["params"]        # the configuration the engine recommends
```

## Eight things that matter (cost mode)

1. **`trial.plan()` yields THREE values** — `(ckpt, tokens_target, kind)`.
2. **`tokens_target` is CUMULATIVE**: load the saved state and train the difference.
3. **The cheap signal at every checkpoint; the judged metric only where `study.needs_judged_metric(ckpt)`
   says so**, under the name `study.target_key`.
4. **`trial.instruct()`**: falsy ends the session; `.discard` says the configuration is dropped for good
   (free its storage). Otherwise keep it: it may be continued.
5. **Pass `tokens=`**, the cumulative tokens actually trained.
6. **Save before reporting, and tie saved state to the study** (`study.study_id`, or `study.run_id` plus a
   check of the stored study id, as `driver.py` does).
7. **Budgets:** `study.spent_cost` / `study.budget_cost` in tokens, `study.spent` in standard runs.
8. **Seeds:** `seed=N` makes a repetition reproducible.
