# GENERATED FILE -- DO NOT EDIT HERE.
# Emitted by the Stagtrace build from the canonical client source. Edit the source,
# re-run the generator, and the in-sync test will confirm the two still agree.
#!/usr/bin/env python3
"""Minimal driver: one optimisation run against a server.

The client names a registered problem and then does two things — train, and report. The search space,
the checkpoint schedule, how configurations are screened and what is carried over from earlier runs
live on the server, registered against the problem id, so nothing about the search itself is
configured here.

Loop contract
-------------
`trial.plan()` yields work orders as three values, `(ckpt, tokens_target, kind)`:

  ckpt           an opaque 1-based checkpoint index: 1, 2, 3, ... It is neither a fraction nor a
                 token count, and it is used only to label the reading that follows.
  tokens_target  the CUMULATIVE token count this configuration should be trained to. A resumed
                 configuration receives a larger target, never another increment.
  kind           "train" (train to the target, then evaluate) or "eval_at" (an evaluate-only order:
                 evaluate a checkpoint already held, without training; the name is unrelated to the
                 `eval_at` argument of `connect`). Evaluate-only orders are issued only to a study
                 opened with `second_look`, which this file does not use; `saturation_driver.py`
                 handles them.

Each reading is reported with `trial.report(value, step=ckpt, ...)`. `value` is the cheap signal
(normally the validation loss), reported at every checkpoint; configurations are screened on it.
The judged metric — the expensive one the result is judged by — is passed as a keyword named by
`study.target_key`, and only at the checkpoints `study.needs_judged_metric` identifies.

`trial.instruct()` then states what happens to the configuration: truthy means continue, falsy means
the session is over, and `.discard` distinguishes a configuration that is dropped for good (its
stored state may be released) from one that is merely paused (its state must be kept, because a
later session will resume from it).

Stored state belongs to one study. The directory is named after `(study.run_id, trial.number)`;
`study.run_id` is `"<problem>:<seed>"`, which a second study of the same problem and seed shares, so
`study.study_id` is written into the state and checked on loading (see `load_state`). Naming the
directory after `(study.study_id, trial.number)` instead is equally sound and needs no such check;
`saturation_driver.py` does that.

Running it
----------
The helpers at the bottom are stubs, so this file runs on a CPU in seconds and exercises the whole
chain — transport, key, search space, metric names, resume, budget accounting — before any
accelerator is involved. Replace them with real training and real evaluation. It needs a cost-mode
problem or a quality-mode problem with a single metric; for a quality-mode problem with several
metrics use `saturation_driver.py`. All four variables below must be set: a missing one ends the
script with a sentence that names it.

    export STAGTRACE_SERVER=http://<host>:8077      # the endpoint
    export STAGTRACE_API_KEY=<api key>              # issued with it; every request carries it
    export STAGTRACE_PROBLEM=<problem id>           # the problem registered for this run
    export STAGTRACE_SEED=0                         # which repetition
    python examples/driver.py
"""
import os

from stagtrace import tuner

# ---- where to connect, and as whom ---------------------------------------------------------
# Read from the environment so that no address or credential is written into the file. A missing
# variable ends the script at once with a sentence that names it, instead of turning into an obscure
# rejection several calls later.
def _env(name, what):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set. {what}")
    return value


_CHECK = "`python -m stagtrace.tuner.wire --check` lists the problem ids of the endpoint."
SERVER  = _env("STAGTRACE_SERVER", 'Set it to the endpoint, e.g. "http://10.1.2.3:8077".')
API_KEY = _env("STAGTRACE_API_KEY", "Set it to the API key issued with the endpoint.")
PROBLEM = _env("STAGTRACE_PROBLEM", "Set it to the id of a cost-mode problem, or of a quality-mode problem "
               "with a single metric (this example runs neither kind by default). " + _CHECK)
SEED    = int(_env("STAGTRACE_SEED", "Set it to the number of this repetition: 0, 1, 2, ..."))

# `connect` also falls back to $STAGTRACE_SERVER and $STAGTRACE_API_KEY when `server`/`api_key` are
# omitted, so both spellings are equivalent. They are passed explicitly below to keep it visible
# where the credential is used.

# ---- the run -------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------------
# Stubs. Replace with real training and evaluation. `train_to` returns the actual cumulative token
# count, which is what `tokens=` carries — a step count times a nominal batch size overshoots it.
import json
import math
import shutil
from pathlib import Path

RUNS = Path(os.environ.get("RUNS_DIR", "runs"))


def new_model(cfg):
    # The study is written in so `load_state` can tell this study's checkpoints from an earlier
    # study's. See the note there.
    return {"cfg": cfg, "tokens": 0.0, "study": study.study_id}


def state_dir(run_id, number):
    """One directory per (run, configuration). `run_id` is "<problem>:<seed>", so two repetitions
    of one problem cannot collide; a name built from the problem alone would have them overwrite
    each other. The colon is replaced because it is not portable in path names."""
    return RUNS / f"{run_id.replace(':', '-')}-t{number:03d}"


def load_state(run_id, number):
    """State from THIS study, or None.

    `run_id` is "<problem>:<seed>", so a second study of one problem and seed lands in the same
    directories as the first. It draws DIFFERENT configurations for the same trial numbers, so
    resuming the earlier study's checkpoint here would train, and report readings for, a
    configuration the server never drew. The study is therefore written into the state, and state
    written by another study is ignored: a stale directory then costs a retrain, never a wrong answer.
    """
    p = state_dir(run_id, number) / "state.json"
    if not p.is_file():
        return None
    saved = json.loads(p.read_text())
    return saved if saved.get("study") == study.study_id else None


def save_state(model, run_id, number):
    d = state_dir(run_id, number)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "state.json.tmp"                   # written aside, then moved: a crash leaves no half-written state
    tmp.write_text(json.dumps(model))
    tmp.replace(d / "state.json")


def drop_state(run_id, number):
    shutil.rmtree(state_dir(run_id, number), ignore_errors=True)


def train_to(model, tokens_target):
    """Train to `tokens_target` CUMULATIVE tokens, continuing from whatever the model already holds.

    A target EQUAL to what the model holds is the order that was in flight when a driver crashed
    after saving: nothing is trained, the checkpoint is only evaluated and reported again. A target
    BELOW it is a driver fault (a target treated as an increment retrains a prefix), so it raises.
    """
    if tokens_target < model["tokens"]:
        raise AssertionError(
            f"target {tokens_target:,.0f} is below the {model['tokens']:,.0f} already trained; "
            f"targets are cumulative")
    model["tokens"] = float(tokens_target)           # a real trainer trains the difference here
    return model["tokens"]


def evaluate_cheap(model):
    """The cheap signal (validation loss), computed at every checkpoint. Screening is decided on it."""
    return 2.0 + abs(math.log10(model["cfg"]["learning_rate"]) + 4.0) - 0.05 * (model["tokens"] / 4e6)


def evaluate_judged(model):
    """The judged metric. Computed only where the schedule calls for it."""
    return 1.0 / evaluate_cheap(model)
# --------------------------------------------------------------------------------------------


if __name__ == "__main__":
    print(f"{study.description}\n  budget {study.budget_cost:,.0f} tokens"
          f"   judged on {study.target_key!r}   evaluated at {study.eval_at}")
    study.optimize(objective)
    best = study.recommendation["params"]        # the configuration the engine recommends
    print(f"\nspend {study.spent_cost:,.0f} of {study.budget_cost:,.0f} tokens "
          f"over {len(study.trials)} sessions")
    print("recommended:", ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in list(best.items())[:5]), "...")
