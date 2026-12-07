# GENERATED FILE -- DO NOT EDIT HERE.
# Emitted by the Stagtrace build from the canonical client source. Edit the source,
# re-run the generator, and the in-sync test will confirm the two still agree.
#!/usr/bin/env python3
"""A complete driver for a quality-mode study: the best model a training budget can buy, judged by a weighted
mix of metrics, with a goal and a hard minimum on other metrics.

The file has five parts:

  1. THE STUDY        everything that defines the study, in one place
  2. OPEN IT          one call
  3. THE TRAINING     the function the server calls for each configuration
  4. STUBS            replace these with the real training and evaluation
  5. RUN              runs the study and prints the result

Run it as it is to see the whole flow in seconds (the stubs train nothing):

    export STAGTRACE_SERVER=https://<the server address>
    export STAGTRACE_API_KEY=<the api key>
    python examples/saturation_driver.py

To continue a study (after a crash, or with a larger budget once it has finished), set
STAGTRACE_RESUME to the study_id it printed at the start and run it again.
"""
import json
import math
import os
import shutil
from pathlib import Path

from stagtrace import tuner


# =============================================================================================================
# 1. THE STUDY: everything that defines it
# =============================================================================================================

SERVER  = os.environ.get("STAGTRACE_SERVER")    # the server address
API_KEY = os.environ.get("STAGTRACE_API_KEY")
RESUME  = os.environ.get("STAGTRACE_RESUME")    # the study_id of a study to continue, or unset
SEED    = 0

NAME  = "example study"             # any name: shown in progress and in the server's record
PRIOR = "lora-llm"                  # start from configurations that did well in LoRA fine-tuning (or None)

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
    name=NAME, space=SPACE, prior=PRIOR,
    seed=None if RESUME else SEED,  # a resumed study keeps the seed it was opened with
    resume=RESUME,
    tokens_per_run=TOKENS_PER_RUN, budget=BUDGET, dataset_tokens=DATASET_TOKENS, epochs=EPOCHS,
    eval_budget=EVAL_BUDGET,
    target_weights=TARGET, target_direction="maximize", constraints=CONSTRAINTS,
)
RUNS = RUNS / str(study.study_id)
print(f"study_id {study.study_id}   (set STAGTRACE_RESUME to this to continue it)")
print(f"watch it from another shell:  python -m stagtrace.tuner.wire --progress {study.study_id}")


# =============================================================================================================
# 3. THE TRAINING: called by the server once per session of one configuration
# =============================================================================================================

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


# =============================================================================================================
# 4. STUBS: replace with the real training and evaluation
# =============================================================================================================

def new_model(cfg):
    """A fresh model (here: a dict) for the configuration `cfg`."""
    return {"cfg": cfg, "tokens": 0.0}


def train_to(model, tokens_target):
    """Train until the model has seen `tokens_target` tokens IN TOTAL, continuing from what it already holds,
    at a constant learning rate (a configuration may be continued further than first planned). If it already
    holds exactly that many (the driver crashed after saving), train nothing. Returns the tokens trained."""
    if study.lost:                                  # another driver took the study over: stop
        raise RuntimeError(study.lost)
    if tokens_target < model["tokens"]:
        raise AssertionError(f"target {tokens_target:,.0f} is below the {model['tokens']:,.0f} already trained")
    model["tokens"] = float(tokens_target)          # a real trainer trains the difference here
    return model["tokens"]


def evaluate_cheap(model):
    """The cheap signal, normally the validation loss."""
    return 2.0 + 0.5 * abs(_x(model) - 0.5) - 0.02 * (model["tokens"] / TOKENS_PER_RUN)


def evaluate_metrics(model):
    """Every metric of TARGET and CONSTRAINTS, as numbers (here invented: target metrics that keep rising, a
    valid-output rate learned early, a consistency rate that some configurations never bring to the minimum).
    If an evaluation fails, retry it; if it still fails, let the error stop the driver and resume the study."""
    d, x = model["tokens"] / TOKENS_PER_RUN, _x(model)
    rise = 1 - math.exp(-d / 6.0)
    return {"accuracy": (0.75 - 0.2 * x) * rise, "f1": (0.60 - 0.1 * x) * rise,
            "valid_output": 0.995 * (1 - math.exp(-d / 0.2)),
            "consistency": (0.87 + 0.11 * x) * (1 - math.exp(-d / 1.5))}


def _x(model):                                      # the stubs' stand-in for "how good this configuration is"
    lo, hi, log = study.space["learning_rate"][1:4]
    v = model["cfg"]["learning_rate"]
    return math.log(v / lo) / math.log(hi / lo) if log else (v - lo) / (hi - lo)


def state_dir(number):
    return RUNS / f"trial_{number:04d}"


def checkpoint_dir(number, ckpt):
    return RUNS / "evaluated" / f"trial_{number:04d}_ckpt_{ckpt:02d}"


def load_state(number):
    f = state_dir(number) / "state.json"
    return json.loads(f.read_text()) if f.is_file() else None


def save_state(model, number):
    """Save the training state (model, optimiser, data position). Written aside, then moved, so a crash never
    leaves half a file."""
    d = state_dir(number)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "state.json.tmp"
    tmp.write_text(json.dumps(model))
    tmp.replace(d / "state.json")


def keep_checkpoint(number, ckpt):
    """Keep a copy of the model at an evaluated checkpoint (with real training: the adapter weights)."""
    dst = checkpoint_dir(number, ckpt)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(state_dir(number), tmp)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)


# =============================================================================================================
# 5. RUN, AND PRINT THE RESULT
# =============================================================================================================

if __name__ == "__main__":
    study.optimize(objective)
    ro = study.recommendation["readout"]
    print("\nconfiguration:", study.recommendation["params"])
    print(f"use trial {ro['trial_number']}, checkpoint {ro['ckpt']} ({ro['tokens']:,.0f} tokens): "
          f"{checkpoint_dir(ro['trial_number'], ro['ckpt'])}")
    print("metrics there:", {k[7:]: round(v, 4) for k, v in ro.items() if k.startswith("metric_")})
    print(f"target: {ro['judged']:.4f} as read; {ro['smoothed']:.4f} fitted along its curve; "
          f"{ro['cautious']:.4f} cautious (not a lower bound)" if ro.get("cautious") is not None
          else f"target: {ro['judged']:.4f} as read")
    print(f"accepted (no metric below its minimum): {ro.get('feasible')}   every goal met: {ro.get('meets_goals')}   "
          f"deducted from the target: {ro.get('deduction')}")
    print(f"evaluations used: {ro['evals']} of {ro['max_evals']}")
    spent, budget = ro["spent"] * TOKENS_PER_RUN, ro["budget"] * TOKENS_PER_RUN     # the result counts in standard runs
    print(f"training budget used: {spent:,.0f} of {budget:,.0f} tokens = {spent / COMPLETE:.2f} of "
          f"{budget / COMPLETE:.2f} complete trainings (in standard runs: {ro['spent']:.1f} of {ro['budget']:.1f} runs)")
    if ro.get("ended_because"):
        print(f"ended because: {ro['ended_because']} ({ro.get('ended_note')})")
