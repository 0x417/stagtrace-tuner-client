# GENERATED FILE -- DO NOT EDIT HERE.
# Emitted by the Stagtrace build from the canonical client source. Edit the source,
# re-run the generator, and the in-sync test will confirm the two still agree.
#!/usr/bin/env python3
"""A complete driver for a quality-mode study: the best model a training budget can buy, judged by a weighted
mix of metrics, with thresholds (a goal and a hard minimum) on other metrics.

Copy this file and replace the stubs at the bottom (`train_to`, `evaluate_cheap`, `evaluate_metrics`, and
the state helpers) with the real training and evaluation. The README of the client repository explains every
step; the comments here say what each line is for.

Run it as it is to see the whole flow in seconds (the stubs train nothing):

    export STAGTRACE_SERVER=https://<the server address>
    export STAGTRACE_API_KEY=<the api key>
    python examples/saturation_driver.py

To continue a study (after a crash, or with a larger budget once it has finished), set
`STAGTRACE_RESUME` to the study_id it printed at the start and run it again.
"""
import json
import math
import os
import shutil
from pathlib import Path

from stagtrace import tuner

def _env(name, what):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set. {what}")
    return value


SERVER  = _env("STAGTRACE_SERVER", 'Set it to the endpoint, e.g. "https://tuner.example.com".')
API_KEY = os.environ.get("STAGTRACE_API_KEY")
SEED    = int(os.environ.get("STAGTRACE_SEED", "0"))
RESUME  = os.environ.get("STAGTRACE_RESUME")          # the study_id of a study to continue, or unset

# ---- the study ------------------------------------------------------------------------------
NAME  = "example study"             # any name: shown in progress and in the server's record
PRIOR = "lora-llm"                  # start from configurations that did well in LoRA fine-tuning (or None)

# The hyperparameters to search and their ranges: (type, low, high, log scale). The trainer below must accept
# every one of them. Rename, add or remove freely; ranges are the caller's choice.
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

# ---- the task, in its own numbers -----------------------------------------------------------
# Sizes are in training tokens. A COMPLETE TRAINING is EPOCHS passes over the data; a STANDARD RUN
# (TOKENS_PER_RUN) is the much shorter unit in which configurations are first compared (screened).
DATASET_TOKENS = 40_000_000         # one pass over the training data
EPOCHS         = 3                  # passes of a complete training
COMPLETE       = EPOCHS * DATASET_TOKENS        # a complete training: 120M tokens here
TOKENS_PER_RUN = 5_000_000          # a standard run: about 2 % of BUDGET, never above 1/34 of it (README)
BUDGET         = 240_000_000        # training tokens for the whole search: two complete trainings
EVAL_BUDGET    = 40                 # metric evaluations in total
SECOND_LOOK    = None               # off. Set to 2 to keep two back for a second look (needs a second evaluation set)

TARGET      = {"accuracy": 0.6, "f1": 0.4}                               # the weighted mix to maximise
# A threshold per metric: at or above "goal" nothing is deducted; between "goal" and "min" the checkpoint
# is accepted with a deduction from the target; below "min" it is never delivered.
CONSTRAINTS = {"valid_output": {"goal": 0.97, "min": 0.93},
               "consistency":  {"goal": 0.95, "min": 0.90}}

study = tuner.connect(
    "quality",                          # the template: the best model within a budget, several metrics
    server=SERVER, api_key=API_KEY,
    name=NAME, space=SPACE, prior=PRIOR,
    seed=None if RESUME else SEED,      # a resumed study keeps the seed it was opened with
    resume=RESUME,
    tokens_per_run=TOKENS_PER_RUN, budget=BUDGET, dataset_tokens=DATASET_TOKENS, epochs=EPOCHS,
    eval_budget=EVAL_BUDGET, second_look=SECOND_LOOK,
    target_weights=TARGET, target_direction="maximize", constraints=CONSTRAINTS,
)
print(f"study_id {study.study_id}   (set STAGTRACE_RESUME to this to continue it)")
print(f"watch it from another shell:  python -m stagtrace.tuner.wire --progress {study.study_id}")
print(f"checkpoints, in tokens: {[int(f * TOKENS_PER_RUN) for f in study.ladder]}")     # study.ladder: in standard runs

RUNS = Path(os.environ.get("RUNS_DIR", "runs")) / str(study.study_id)


def objective(trial):
    # One suggest_* call per hyperparameter the problem declares; `study.space` lists them with their ranges.
    cfg = {}
    for name, spec in study.space.items():
        if spec[0] == "float":
            cfg[name] = trial.suggest_float(name, spec[1], spec[2], log=bool(spec[3]))
        elif spec[0] == "int":
            cfg[name] = trial.suggest_int(name, int(spec[1]), int(spec[2]), log=bool(spec[3]))
        else:
            cfg[name] = trial.suggest_categorical(name, list(spec[1]))

    model = load_state(trial.number) or new_model(cfg)            # resume a prior session
    cheap = None
    for ckpt, tokens_target, kind in trial.plan():               # one work order at a time
        if kind == "eval_at":
            # A SECOND LOOK (an evaluate-only order): no training. Load the copy kept at that checkpoint and
            # evaluate it on the second set of records.
            kept = load_checkpoint(trial.number, ckpt)
            again = evaluate_metrics(kept, other_records=True)
            trial.report(evaluate_cheap(kept), step=ckpt, tokens=kept["tokens"],
                         per_doc=per_document_scores(again), doc_set="validation_b", **again)
            if not trial.instruct():
                break
            continue
        tokens = train_to(model, tokens_target)                   # cumulative; constant learning rate
        save_state(model, trial.number)       # before evaluating: an evaluation that raises costs no training
        cheap = evaluate_cheap(model)                             # validation loss, at every checkpoint

        metrics, documents = {}, {}
        if study.needs_judged_metric(ckpt):
            metrics = evaluate_metrics(model)                     # the target AND every constraint metric
            # OPTIONAL (README, section 8): the score of every evaluated document, per metric, in a fixed
            # document order, and a name for the set of documents. Recorded with the reading, used by nothing
            # in the search. Leave both arguments out when the evaluation does not produce such scores.
            documents = dict(per_doc=per_document_scores(metrics), doc_set="validation_a")

        # Persisted BEFORE reporting (above). The server may deliver any checkpoint it has a reading for; a
        # crash between the report and the save would leave it without a model.
        if metrics:
            keep_checkpoint(trial.number, ckpt)                   # a copy of every EVALUATED checkpoint
        trial.report(cheap, step=ckpt, tokens=tokens, **documents, **metrics)

        if not trial.instruct():
            break
    return cheap


# --------------------------------------------------------------------------------------------
# Stubs. Replace with real training and evaluation.
def state_dir(number):
    return RUNS / f"trial_{number:04d}"


def new_model(cfg):
    return {"cfg": cfg, "tokens": 0.0}


def load_state(number):
    f = state_dir(number) / "state.json"
    return json.loads(f.read_text()) if f.is_file() else None


def save_state(model, number):
    d = state_dir(number)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "state.json.tmp"                  # written aside, then moved: a crash leaves no half-written state
    tmp.write_text(json.dumps(model))
    tmp.replace(d / "state.json")


def checkpoint_dir(number, ckpt):
    return RUNS / "evaluated" / f"trial_{number:04d}_ckpt_{ckpt:02d}"


def keep_checkpoint(number, ckpt):
    """Copy the state just saved to a place of its own. With real training this is the adapter, not the
    optimiser state: the checkpoint is kept to be delivered, not to be trained on."""
    dst = checkpoint_dir(number, ckpt)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(state_dir(number), tmp)
    shutil.rmtree(dst, ignore_errors=True)      # an order issued again after a crash writes the same copy again
    tmp.rename(dst)


def load_checkpoint(number, ckpt):
    return json.loads((checkpoint_dir(number, ckpt) / "state.json").read_text())


def train_to(model, tokens_target):
    """Train to `tokens_target` CUMULATIVE tokens, continuing from what the model already holds.

    A target EQUAL to what the model holds is the order that was in flight when the driver crashed after
    saving: nothing is trained, the checkpoint is evaluated and reported again. A target below it is a fault.

    A real loop runs for hours here. Check `study.lost` between steps and stop when it is set: it says that
    the study has been resumed by another driver, or that it has stopped on the server."""
    if study.lost:
        raise RuntimeError(study.lost)
    if tokens_target < model["tokens"]:
        raise AssertionError(f"target {tokens_target:,.0f} is below the {model['tokens']:,.0f} already trained")
    model["tokens"] = float(tokens_target)      # a real trainer trains the difference here
    return model["tokens"]


def _x(model):
    name = sorted(model["cfg"])[0]
    lo, hi = study.space[name][1], study.space[name][2]
    v = model["cfg"][name]
    return (math.log(v / lo) / math.log(hi / lo)) if study.space[name][3] else (v - lo) / (hi - lo)


def evaluate_cheap(model):
    return 2.0 + 0.5 * abs(_x(model) - 0.5) - 0.02 * (model["tokens"] / TOKENS_PER_RUN)


def evaluate_metrics(model, other_records=False):
    """The target metrics and the constraint metrics, each in [0, 1]. Here: targets that keep rising for many
    standard runs, a valid-output metric learned within one, and a consistency metric that some configurations bring
    to the goal, some only into the accepted band, and some not even to the minimum."""
    d, x = model["tokens"] / TOKENS_PER_RUN, _x(model)
    rise = 1 - math.exp(-d / 6.0)
    if other_records:                 # a second validation sample reads a little differently
        rise *= 1.0 + 0.01 * math.sin(7.0 * d + 3.0 * x)
    return {"accuracy": (0.75 - 0.2 * x) * rise, "f1": (0.60 - 0.1 * x) * rise,
            "valid_output": 0.995 * (1 - math.exp(-d / 0.2)),
            "consistency": (0.87 + 0.11 * x) * (1 - math.exp(-d / 1.5))}


N_DOCUMENTS = 100                     # documents in the stub's evaluation set


def per_document_scores(metrics):
    """{metric: [one score per evaluated document]}, the documents always in the same order. A real evaluation
    has these first and reports their mean as the metric; this stub goes the other way and spreads each metric
    over 100 documents as zeros and ones with (nearly) that mean."""
    return {name: [1.0 if (j + 0.5) / N_DOCUMENTS < value else 0.0 for j in range(N_DOCUMENTS)]
            for name, value in metrics.items()}


if __name__ == "__main__":
    study.optimize(objective)
    result = study.recommendation
    ro = result["readout"]
    print("\nconfiguration:", result["params"])
    print(f"use trial {ro['trial_number']}, checkpoint {ro['ckpt']} ({ro['tokens']:,.0f} tokens): "
          f"{checkpoint_dir(ro['trial_number'], ro['ckpt'])}")
    print("metrics there:", {k[7:]: round(v, 4) for k, v in ro.items() if k.startswith("metric_")})
    print(f"target as read at that checkpoint: {ro['judged']:.4f}")
    if ro.get("cautious") is not None:
        # `smoothed`: the line fitted through this reading and its neighbours on the curve, read off here.
        # `cautious`: that less one standard error; the delivery is decided by it. Neither is a guarantee.
        print(f"fitted along its curve: {ro['smoothed']:.4f}; less one standard error (the cautious figure, not a "
              f"lower bound): {ro['cautious']:.4f}; noise of one reading: {ro['noise_sd']:.4f}")
    print(f"accepted (no metric below its minimum): {ro.get('feasible')}   every goal met: {ro.get('meets_goals')}   "
          f"deducted from the target: {ro.get('deduction')}")
    if ro.get("second_look"):
        print(f"second look: {ro['judged_second']:.4f}; average of the two readings {ro['judged_mean']:.4f}")
    print(f"where its curve ended: {ro.get('saturation')}   still rising: {ro.get('still_rising')}   "
          f"trained to {ro.get('trained_tokens', 0):,.0f} tokens")
    print(f"evaluations used: {ro['evals']} of {ro['max_evals']}")
    spent, budget = ro["spent"] * TOKENS_PER_RUN, ro["budget"] * TOKENS_PER_RUN     # the result counts in standard runs
    print(f"training budget used: {spent:,.0f} of {budget:,.0f} tokens = {spent / COMPLETE:.2f} of "
          f"{budget / COMPLETE:.2f} complete trainings (in standard runs: {ro['spent']:.1f} of {ro['budget']:.1f} runs)")
    if ro.get("ended_because"):       # which limit ended it: resume with more of that one to continue
        print(f"ended because: {ro['ended_because']} ({ro.get('ended_note')})")
