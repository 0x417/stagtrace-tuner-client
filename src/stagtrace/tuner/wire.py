# GENERATED FILE -- DO NOT EDIT HERE.
# Emitted by the Stagtrace build from the canonical client source. Edit the source,
# re-run the generator, and the in-sync test will confirm the two still agree.
#!/usr/bin/env python3
"""The Stagtrace client: connect to a Stagtrace server, train what it asks for, report what was measured.

One module, standard library only, so it never conflicts with the versions a training stack pins. It can be
installed as a package or copied into a project as this single file.

    from stagtrace import tuner
    study = tuner.connect("<problem id>", ...)      # opens (or resumes) a study on the server
    study.optimize(objective)                                 # runs the training function on its work orders
    print(study.recommendation)                               # the result

What is here:

- `connect(...)` opens a study and returns a `RemoteStudy`. Its `optimize(objective)` calls the training function once
  per session; inside it `trial.plan()` yields the work orders, `trial.report(...)` sends what was measured, and
  `trial.instruct()` says what happens next.
- `progress(study_id)` and `format_progress(...)` read where a study stands, from any process.
- `python -m stagtrace.tuner.wire --check` tests the endpoint and the key and lists the problems;
  `python -m stagtrace.tuner.wire --progress <study_id>` prints where a study stands.

The README of the client repository explains the whole flow with a complete example.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from enum import Enum

class TrialPruned(Exception):
    """Raise inside an objective to end the current session of a trial early. The name is Optuna's, so
    an objective that already prunes ports by changing one import. The readings reported so far stay
    with the server.

    This is the only definition of the class: the server-side engine imports it from here instead of
    defining one of the same name. Two classes with the same name are not the same class, and an
    `except TrialPruned` written for one does not catch the other."""


class TrialState(Enum):
    """The state of a trial. The values are the server-side engine's, verbatim: they are compared and
    logged as strings."""

    RUNNING = "RUNNING"
    PRUNED = "PRUNED"      # paused or dropped: its readings stay with the server, and the same
                           # configuration may be handed out again in a later trial
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"






#: The server's own names for settings, and the `connect` argument each one is. A refusal names the server's.
_SERVER_NAMES = {"total_budget": "budget", "full_run_cost": "tokens_per_run", "full_run": "tokens_per_run",
                 "max_evals": "eval_budget", "epoch_tokens": "dataset_tokens", "max_epochs": "epochs",
                 "target_rungs": "eval_at"}


def _client_names(text: str) -> str:
    """A refusal from the server, with a note of which `connect` argument each server-side name in it is."""
    import re
    seen = [k for k in _SERVER_NAMES if re.search(rf"(?<![A-Za-z_]){k}(?![A-Za-z_])", text)]
    if not seen:
        return text
    return text + " [in connect(): " + ", ".join(f"{k} is {_SERVER_NAMES[k]}" for k in seen) + "]"


class _Transient(Exception):
    """A failure that MIGHT go away on its own: an unreachable host, a dropped socket, a 5xx. Not a
    4xx -- a rejected setting or a wrong key is deterministic, and retrying it only delays the same
    error."""


class Instruction:
    """What the server decided for this configuration after the last reading.

    `report()` returns one bool, and False can mean two different things: the work of this session is
    done and the configuration is continued later (keep its checkpoint), or the configuration is
    dropped for good (its storage can be freed). `instruct()` tells the two apart.

        trial.report(loss, ckpt, tokens=actual)
        ins = trial.instruct()
        if not ins:
            if ins.discard:
                shutil.rmtree(out_dir / str(trial.number))     # dropped for good
            break                                              # otherwise keep it: it is continued later

    `bool(instruction)` is True while this configuration should keep training now, so a loop written
    against `report()`'s bool keeps its shape. `action` is "continue", "pause" or "discard".
    """

    __slots__ = ("action",)

    def __init__(self, action: str):
        self.action = action

    def __bool__(self) -> bool:
        return self.action == "continue"

    @property
    def keep_checkpoint(self) -> bool:
        """Keep this configuration's directory? True unless it was dropped for good. A paused
        configuration is normally continued later, and freeing storage on every falsy instruction
        destroys the checkpoint that continuation depends on."""
        return self.action != "discard"

    @property
    def discard(self) -> bool:
        return self.action == "discard"

    @property
    def paused(self) -> bool:
        return self.action == "pause"

    def __repr__(self) -> str:
        return f"Instruction({self.action!r})"


class _RemoteTrial:
    """One logical trial, its parameters already drawn by the server."""

    def __init__(self, study, number, params, order, last_step=None):
        self._study = study
        self.number = int(number)
        self.params = dict(params)
        # `last_step` HAS OPTUNA'S FrozenTrial MEANING: the last checkpoint an EARLIER session of this
        # configuration reached, so a continued session knows where to pick up
        # (`start = trial.last_step or 0`). It is not a live counter, and `report()` does not update it.
        # The server holds that history, so the server sends it.
        self.last_step = None if last_step is None else int(last_step)
        self._asked: set = set()        # parameters the objective actually read; see `_serve`
        # WAS THIS SESSION GIVEN ANY WORK AT ALL? Recorded from the server's own reply, not inferred from
        # how far the driver has iterated: "the server issued no work" and "the driver has not reached
        # its loop yet" both show zero orders consumed, and only the first of them makes `instruct()`
        # before any `report()` legitimate.
        self._session_empty = order is None
        self._order = order          # ONE order at a time; the next arrives with report()'s reply
        self._session_over = order is None
        self.state = TrialState.RUNNING
        self.intermediate_values: dict[int, float] = {}
        self.signals: dict[int, dict] = {}
        self.value: float | None = None
        self.tokens_actual = 0.0
        self._continue: bool | None = None
        self._aborted = False

    # -- Optuna-identical suggest signatures ---------------------------------------------------
    @staticmethod
    def _norm(spec):
        """Compare a declaration against a suggest call WITHOUT counting defaults as differences.

        `suggest_float("lr", 3e-5, 4e-4, log=True)` builds `("float", 3e-5, 4e-4, True, None)`: five
        elements, the last being the `step=None` default, while the natural declaration is the
        four-element `("float", 3e-5, 4e-4, True)`. Compared raw, the two would differ although every
        element the declaration contains is right. So trailing "not set" markers are stripped from both
        sides, and the numbers are compared as floats so that `32` and `32.0` are the same bound.
        """
        t = list(spec)
        while t and t[-1] in (None, False, 1):    # step=None, log=False, step=1 -- all "unset"
            t.pop()
        out = []
        for x in t:
            if isinstance(x, (list, tuple)):
                # A CHOICE LIST IS A SEQUENCE, AND JSON HAS ONLY ONE KIND. The declared space arrives as
                # a LIST and `suggest_categorical` builds a TUPLE; both are compared as tuples, otherwise
                # every categorical parameter would be refused at its first suggest call.
                out.append(tuple(x))
                continue
            try:
                out.append(float(x))
            except (TypeError, ValueError):
                out.append(x)
        return tuple(out)

    def _get(self, name, spec):
        declared = self._study._space.get(name)
        if declared is not None and self._norm(declared) != self._norm(spec):
            raise ValueError(
                f"parameter '{name}' was declared to the server as {tuple(declared)} but suggested "
                f"as {tuple(spec)}. The server drew this configuration against the declared box, "
                f"so this cannot be remapped -- fix the declaration or the suggest call.")
        if name not in self.params:
            raise ValueError(
                f"parameter '{name}' was suggested but never declared in space=. The server draws "
                f"whole configurations, so every knob the objective asks for must be in the box.")
        self._asked.add(name)
        return self.params[name]

    def suggest_float(self, name, low, high, *, step=None, log=False):
        return float(self._get(name, ("float", float(low), float(high), bool(log), step)))

    def suggest_int(self, name, low, high, step=1, log=False):
        return int(self._get(name, ("int", int(low), int(high), bool(log), int(step))))

    def suggest_categorical(self, name, choices):
        return self._get(name, ("cat", tuple(choices)))

    # -- the work order ------------------------------------------------------------------------
    def plan(self):
        """The work orders of this session, one at a time: `(checkpoint, cumulative_target, kind)`.

        `checkpoint` is the 1-based index to report under. `cumulative_target` is how much this
        configuration should have trained in total when it gets there, in tokens (cumulative, not an
        increment: train only the difference to what the saved state already holds). `kind` is `"train"` (train up to the target, then report) or `"eval_at"` (do
        not train: load the checkpoint already saved at that index, evaluate it, report).

        A GENERATOR, deliberately: the server decides the next order from the reading just reported, so
        the next order exists only after `report()`. Collecting this into a list up front ends the
        session after its first order.
        """
        while self._order is not None:
            o = self._order
            self._order = None
            self._study._inflight_kind = str(o["kind"])     # what a reading now in hand answers
            yield int(o["ckpt"]), float(o["target"]), str(o["kind"])
        self._session_over = True

    def report(self, value, step, tokens=None, per_doc=None, doc_set=None, **signals) -> bool:
        """Report one checkpoint: `value` is the cheap signal every checkpoint has (a loss), `step` the
        checkpoint index from `plan()`. Returns True while this configuration should keep training in
        this session; `instruct()` gives the full answer.

        `**signals` are the metrics by name, at the checkpoints that need them
        (`study.needs_judged_metric(step)`): every metric of `target_weights` (or the one `target_key`)
        and every constrained metric, all in the same report. A metric under any other name is recorded
        and not used.

        `tokens=` is the ACTUAL number of tokens this configuration has consumed in total to reach this
        checkpoint: cumulative, on the same axis as the target in the work order, not the increment of
        this session. A step count times a nominal batch size overshoots the real figure, so the measured
        count is asked for by name. A configuration is paused and continued, and a cumulative figure
        stays right across that. The study keeps the largest value per configuration and sums those as
        `study.tokens_actual`, so reporting a checkpoint twice counts nothing twice; the server writes
        the figure to its record of the study beside its own accounting.

        `per_doc=` (optional) is the score of every evaluated document, `{metric: [one number per
        document]}`, always in the same document order, and `doc_set=` any name for that set of
        documents. Both are recorded with the reading; the search does not use them, and with
        `noise_aware_delivery` they also inform which checkpoint is delivered. They tell afterwards how
        much of the difference between two readings comes from the documents and how much from the
        model. The server takes at most 16 metrics of at most 2000 documents each; a `per_doc` of
        another shape is dropped (and noted in the record) without refusing the reading.
        """
        payload = {"trial_number": self.number, "step": int(step), "value": float(value),
                   "signals": signals}
        if per_doc is not None:
            # recorded with the reading; no decision of the study reads it (see the docstring)
            # IT MUST NOT COST THE READING IT RIDES WITH (the server holds to the same rule): a per_doc that is not
            # {metric: [number per document]}, e.g. with None for a document that could not be scored, is left out
            # with a note, and the reading is sent.
            try:
                payload["per_doc"] = {str(k): [float(x) for x in v] for k, v in dict(per_doc).items()}
                if doc_set is not None:
                    payload["doc_set"] = str(doc_set)
            except (TypeError, ValueError) as e:
                payload.pop("per_doc", None)
                print(f"tuner client: per_doc was not sent with checkpoint {int(step)} of trial {self.number}: it must "
                      f"be {{metric: [one number per document]}} ({type(e).__name__}: {e}). The reading itself counts.",
                      file=sys.stderr, flush=True)
        if tokens is not None:
            payload["tokens"] = float(tokens)
            self.tokens_actual = max(self.tokens_actual, float(tokens))
            self._study._note_tokens(self.number, self.tokens_actual)
        r = self._study._post("report", payload)
        self.intermediate_values[int(step)] = float(value)
        if signals:
            self.signals[int(step)] = dict(signals)
        # THE SERVER'S OWN REASON, RAISED HERE. When the server refuses a reading (an out-of-range step,
        # for example), the reply carries why, and the caller gets it at the call that caused it instead
        # of a timeout later.
        if r.get("error"):
            self._study._note_taken_over(r["error"])
            raise RuntimeError(f"the optimisation server rejected this reading and the study has "
                               f"stopped:\n{r['error']}")
        self._aborted = bool(r.get("aborted"))
        if "spent" in r:
            self._study._spent_seen = float(r["spent"])    # the budget clock, no extra round trip
        if r.get("warning"):
            # SOMETHING THE SERVER DROPPED WITHOUT REFUSING THE READING (per-document scores over its limits):
            # said once per distinct note, not at every checkpoint.
            said = self._study.__dict__.setdefault("_warned", set())
            if str(r["warning"]) not in said and len(said) < 20:
                said.add(str(r["warning"]))
                print(f"tuner client: {r['warning']}", file=sys.stderr, flush=True)
        self._order = r.get("order")          # the NEXT order rides back with the reply
        self._continue = bool(r.get("continue"))
        return self._continue

    def instruct(self) -> Instruction:
        """What happens to this configuration next: the explicit form of `report()`'s bool.

        Call it after `report()`. Falsy means this session is over; `.discard` then says whether the
        configuration was dropped for good (free its storage) or only paused (keep the directory, it
        is continued later).
        """
        if self._continue is None:
            if self._session_empty:
                # AN EMPTY SESSION IS LEGITIMATE, not a driver error: the server sometimes hands out a
                # configuration that needs no further work in this session. There is nothing to report,
                # so the answer is "paused, keep the checkpoint", and a `trial.instruct().discard` after
                # the driver's loop works on such a session too.
                return Instruction("pause")
            raise RuntimeError("call trial.report(...) before trial.instruct(): the instruction is "
                               "the scheduler's answer to a reading, and no reading has been sent")
        if self._aborted:
            return Instruction("discard")
        if not self._continue or self._order is None:
            # SESSION OVER, CONFIGURATION KEPT. `report()` returning True does not mean that there is
            # more work: a session ordinarily ends by the server not issuing another order, and a driver
            # that reads only the bool never learns of it.
            return Instruction("pause")
        return Instruction("continue")

    @property
    def aborted(self) -> bool:
        """Was the configuration dropped for good (True), or was the session only paused? Storage may
        be freed only when this is True: freeing it on every False from `report()` destroys the
        checkpoint of every paused configuration, which then cannot be continued."""
        return self._aborted

    def should_prune(self) -> bool:
        """Always False. Present so that an Optuna-style objective runs unchanged; the server's decision
        comes back from `report()` and `instruct()`."""
        return False


class RemoteStudy:
    """A study on the server, as the driver sees it: `optimize(objective)` runs it, `recommendation` is
    its answer. `optimize` takes no `n_trials`: the server decides when the study is finished."""

    @property
    def spent(self) -> float:
        """Budget consumed so far, in complete training runs (1.0 is the cost of one run). Updated from
        the reply to each `report()`, so it is current as of the last reading the driver sent; a resumed
        study starts from what the study had spent before (a server that predates this starts it at 0).
        `spent_cost` is the same in the unit of the budget.
        """
        return float(getattr(self, "_spent_seen", 0.0))

    @property
    def space(self) -> dict:
        """The search space the SERVER draws from: `{name: (kind, low, high, log)}` for a `"float"` or
        an `"int"` parameter, `{name: ("cat", choices)}` for a categorical one.

        A driver needs it: the objective has to call `suggest_*` once per parameter with the matching
        bounds. A copy, so that a caller cannot edit the space the suggest calls are checked against.
        """
        return {k: tuple(v) for k, v in self._space.items()}

    #: `target_key` (set in `__init__`) is the name under which the judged metric is reported. It comes
    #: from the server, so a driver reads it instead of hard-coding it. Report the metric at the
    #: checkpoints `needs_judged_metric` names, not at each one:
    #:     if study.needs_judged_metric(ckpt):
    #:         signals[study.target_key] = expensive_eval(model)
    #: A study that never receives a metric under this name has nothing to compare configurations by;
    #: `optimize` raises when the server reports that.

    @property
    def run_id(self) -> str:
        """`"<problem>:<seed>"`: a name for this run, derived from the problem and the seed.

        Convenient for labelling what the driver keeps: log lines and, above all, directories. Two
        repetitions of one problem differ only in the seed, so a name built from the problem alone has
        them overwrite each other. A second run with the same problem and seed has the same `run_id`
        and a different `study_id`: saved state should record `study_id` as well.
        """
        return f"{self.problem}:{self.seed}"

    def needs_judged_metric(self, ckpt) -> bool:
        """Does THIS checkpoint need the expensive, judged metric?

        The loop variable `ckpt` is a 1-based index (1, 2, 3, ...), while the schedule is set in
        fractions of a run (`eval_at=(0.5, 1.0)`). This method answers the question the driver has,
        without the driver translating between the two:

            for ckpt, tokens_target, kind in trial.plan():
                loss = cheap_eval(model)
                signals = {}
                if study.needs_judged_metric(ckpt):
                    signals[study.target_key] = expensive_eval(model)
                trial.report(loss, ckpt, tokens=used, **signals)

        With no schedule in force every checkpoint is an evaluation point, so this returns True
        throughout.
        """
        steps = self.eval_steps
        return True if not steps else int(ckpt) in steps

    @property
    def ladder(self) -> tuple:
        """The depths at which this study places checkpoints, as fractions of one complete run.

        `plan()` yields the same depths in the caller's own unit. `eval_at` is resolved against this
        set: a requested evaluation depth that was not already a checkpoint is inserted, so the set may
        differ from the one registered for the problem; `study.description` says so when it does.
        """
        return tuple(self._ladder) if self._ladder else ()

    @property
    def eval_at(self) -> tuple:
        """The evaluation schedule as FRACTIONS of one complete run: `(0.5, 1.0)` is halfway and at the
        end. `eval_steps` gives the same schedule as checkpoint indices. `connect(eval_at=...)` takes
        fractions, not token counts."""
        return tuple(self._eval_at) if self._eval_at else ()

    @property
    def eval_steps(self) -> tuple:
        """The checkpoint indices at which the judged metric is NEEDED; `()` means every one.

        The judged metric is usually far more expensive to compute than the cheap signal reported at
        every checkpoint, so it is produced only at the checkpoints named here. The schedule comes from
        the server, so a driver does not have to guess it or pay for the metric at every checkpoint.
        `needs_judged_metric(ckpt)` asks the same question and also covers the empty schedule:

            loss = cheap_eval(model)                     # every checkpoint
            signals = {study.target_key: expensive_eval(model)} if study.needs_judged_metric(ckpt) else {}
            trial.report(loss, ckpt, tokens=used, **signals)

        Reporting the judged metric more often than this does not harm the search, but that compute is
        not counted in the budget; reporting it less often leaves the study without the readings it
        compares configurations by.
        """
        return tuple(self._eval_steps) if self._eval_steps else ()

    def _note_tokens(self, number, cumulative) -> None:
        self._tokens_by_trial[int(number)] = float(cumulative)

    @property
    def tokens_actual(self) -> float:
        """Real tokens consumed across the study, from `report(..., tokens=...)`: the sum of each
        configuration's largest reported CUMULATIVE count (see `report`). `spent_cost` is the server's
        own accounting of the same study; the two are counted differently, and a gap between them is
        information, not an error."""
        return float(sum(self._tokens_by_trial.values()))

    @property
    def spent_cost(self) -> float:
        """Budget consumed so far in the unit of the budget (tokens, normally): `spent` times the cost
        of one complete run."""
        return float(self.spent) * float(getattr(self, "_unit", 1.0) or 1.0)

    @property
    def budget_cost(self) -> float:
        """The study's total budget in that same unit: what `spent_cost` counts towards."""
        return float(getattr(self, "_budget_cost", 0.0))

    def __init__(self, base_url, space=None, api_key=None, timeout=900.0, problem=None, **cfg):
        self._spent_seen = 0.0
        self._tokens_by_trial: dict = {}        # trial number -> its largest reported cumulative count
        self._seq = 0                           # numbers the calls that change the study; see `_raw`
        self._api_key = api_key
        self._base = base_url.rstrip("/")
        self._space = {k: tuple(v) for k, v in (space or {}).items()}
        self._timeout = float(timeout)
        self.trials: list[_RemoteTrial] = []
        body = dict(cfg)
        body["api_key"] = api_key
        # WHAT THIS CLIENT CAN DO, so the server can refuse at once a study this client could not carry through
        # (a problem with hours-long work orders needs the keep-alive; second looks need "eval_at" orders),
        # instead of failing hours into it.
        body["client"] = {"protocol": PROTOCOL, "features": list(FEATURES)}
        if problem:
            # THE USUAL FORM: a problem id and little else. The search space, the budget, the checkpoint
            # schedule, the target and every other search setting are registered on the server. Whatever
            # is in `cfg` is checked ON THE SERVER against the list of settings this problem lets a
            # caller change, and refused by name if it is not on it: the server owns that policy.
            body["problem"] = str(problem)
        else:
            body["space_spec"] = {k: list(v) for k, v in self._space.items()}
        r = self._raw("POST", "/v1/studies", body)
        self._create_body = dict(body)          # to reattach to the study if the server loses the session
        self._reattaches = 0
        self.study_id = r["study_id"]
        # WHERE THIS CLIENT'S REQUESTS GO. The same as `study_id`, except for a resumed study: that keeps
        # the id of the study it continues and gets an address of its own, so a driver still attached to
        # the interrupted session cannot be mistaken for this one.
        self._session = r.get("session") or self.study_id
        self.problem = problem
        self.description = r.get("description")
        self.name = r.get("name")                   # the caller's name for the study (templates), or None
        # THE SEED IN FORCE, always -- the server fixes one if the caller did not. Use it to namespace
        # anything stored on disk: `trial.number` alone collides across repetitions, so two seeds
        # would share a checkpoint directory and overwrite each other.
        self.seed = r.get("seed")
        self.target_key = str(r.get("target_key") or "target")
        #: THE OBJECTIVE IN FORCE, in words: "maximise 0.6*a + 0.4*b subject to ..." under
        #: `target_weights`, where `target_key` is only the name passed (or the registered one) and is not
        #: what the study judges by. From a server that predates the field it is `target_key`.
        self.objective = str(r.get("objective") or self.target_key)
        # WHAT THE STUDY HAS SPENT ALREADY: not zero for a resumed study, before its first report.
        if r.get("spent") is not None:
            self._spent_seen = float(r["spent"])
        #: The metrics this problem is known to work with -- a HINT, not a restriction. Pass
        #: `target_key=` to `connect` to choose which one decides the search; ANY name is accepted,
        #: including one absent from this list, so a caller may optimise a score of their own.
        #: Every reported metric is recorded against its checkpoint in the server's record of the study,
        #: whatever it is called; only `target_key` is optimised on.
        self.metrics = list(r.get("metrics") or ())
        self._eval_steps = r.get("eval_steps")
        self._eval_at = r.get("eval_at")
        self._ladder = r.get("ladder")
        self._unit = float(r.get("full_run_cost") or 1.0)
        self._budget_cost = float(r.get("budget_cost") or 0.0)
        # THE SEARCH SPACE COMES BACK FROM THE SERVER and becomes what `suggest_*` is checked against.
        # With a problem id the client declares nothing, so without this there would be no guard between
        # "the objective asked for lr in [1e-5,1e-3]" and "the server drew it from [1e-4,1e-2]":
        # plausible numbers, a different search, and no trace in the results. A client that declared a
        # space of its own gets that space echoed, so a disagreement there is a transport fault and is
        # raised.
        srv = {k: tuple(v) for k, v in (r.get("space") or {}).items()}
        if srv:
            if self._space:
                for name, spec in self._space.items():
                    got = srv.get(name)
                    if got is None or _RemoteTrial._norm(got) != _RemoteTrial._norm(spec):
                        raise RuntimeError(
                            f"the server's box for '{name}' is {got}, but this client declared "
                            f"{tuple(spec)}. The server draws the configurations, so this would "
                            f"run a different search than the one declared.")
            self._space = srv

    # -- transport ------------------------------------------------------------------------------
    #: How many times one request is tried, and the base of the backoff in seconds: 5 attempts with
    #: waits of 1, 2, 4 and 8 s, about 15 s in all. That covers a dropped packet. The calls of the study's
    #: loop are carried further than that, through a server restart or outage: see `RECONNECT_S`.
    RETRIES = 5
    BACKOFF = 1.0

    def _raw(self, method, path, body=None):
        """One request, retried on TRANSIENT failure only.

        RETRYING A CALL THAT CHANGES THE STUDY IS SAFE ONLY BECAUSE THE SERVER RECOGNISES A REPEAT.
        `report` and `session_end` advance the study; a retry of a request whose REPLY was lost would
        otherwise report the same reading twice. Each such call carries a rising `seq`, and a repeat of
        the last one gets the stored reply instead of being applied again.

        A 4xx is NOT retried: a rejected setting or a wrong key is deterministic, and retrying it turns
        an immediate, readable error into fifteen seconds of silence followed by the same error.
        """
        import time as _time
        if body is not None and path.rsplit("/", 1)[-1] in ("report", "session_end") and "seq" not in body:
            self._seq += 1
            body = dict(body, seq=self._seq)
        last = None
        for attempt in range(self.RETRIES):
            try:
                return self._raw_once(method, path, body)
            except _Transient as e:
                last = e.__cause__ or e
                if attempt == self.RETRIES - 1:
                    break
                _time.sleep(self.BACKOFF * (2 ** attempt))
        raise RuntimeError(
            f"cannot reach the optimisation server at {self._base} after {self.RETRIES} attempts "
            f"({last}). Check the endpoint URL, the network route and the API key. "
            f"check the tailnet and the API key. If the server is still up, the study is alive on "
            f"it and these calls are idempotent, so retrying the same step resumes rather than "
            f"double-reporting.") from None

    def _raw_once(self, method, path, body=None):
        data = json.dumps(body if body is not None else {}).encode()
        headers = {"Content-Type": "application/json"}
        if getattr(self, "_api_key", None):
            # ON EVERY REQUEST, not only in the body of the call that opens the study: every endpoint
            # of a study checks the key.
            headers["X-API-Key"] = str(self._api_key)
        req = urllib.request.Request(self._base + path, data=data, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:600]
            if 500 <= e.code < 600:
                raise _Transient(f"{e.code}: {detail}") from e     # the server may recover
            raise RuntimeError(f"server {e.code} on {method} {path}: "
                               f"{_client_names(detail)}") from None
        except urllib.error.URLError as e:
            raise _Transient(f"unreachable: {e.reason}") from e
        except (TimeoutError, OSError) as e:                       # a dropped socket mid-study
            raise _Transient(f"{type(e).__name__}: {e}") from e

    #: How long a call that carries the driver's work keeps trying to reach a server that does not answer, and how
    #: long it waits between tries. A reading can stand for hours of training: it is not dropped over a restart.
    RECONNECT_S = 1800.0
    RECONNECT_WAIT = 15.0

    def _post(self, leaf, body=None):
        """One call of the study's loop (`next`, `report`, `session_end`), carried through two kinds of trouble on
        the server's side: it does not answer for a while (kept trying for `RECONNECT_S`), or it answers that it
        no longer has this session (it was restarted: the client reattaches to the study and hands in what it
        has). The idempotency stamp is set once, so a repeat is recognised as one."""
        import time as _time
        if getattr(self, "_lost", None):
            raise RuntimeError(self._lost)
        if body is not None and leaf in ("report", "session_end") and "seq" not in body:
            self._seq += 1
            body = dict(body, seq=self._seq)
        deadline, gone = None, None
        while True:
            try:
                if gone is not None:
                    return self._reattach(leaf, body, gone)
                return self._raw("POST", f"/v1/studies/{self._session}/{leaf}", body)
            except RuntimeError as e:
                msg = str(e)
                # A SERVER THAT IS AWAY, not one that answers with a fault of its own: a 500 is the server's
                # verdict and repeating the call for half an hour would only repeat it (502-504 are what a
                # proxy in front of a restarting server says).
                if (msg.startswith("cannot reach") and self.RECONNECT_S > 0
                        and not any(f"(HTTP Error {c}" in msg or f"({c}:" in msg for c in (500, 501))):
                    if deadline is None:
                        deadline = _time.time() + self.RECONNECT_S
                        print(f"tuner client: the server does not answer; trying again for up to "
                              f"{self.RECONNECT_S / 60:.0f} minutes before giving this call up", file=sys.stderr, flush=True)
                    if _time.time() < deadline:
                        _time.sleep(self.RECONNECT_WAIT)
                        continue
                    raise
                if "resumed by another client" in msg and not getattr(self, "_lost", None):
                    self._lose("this study was resumed by another client and continues there; this driver must stop")
                    raise
                if "404" in msg and "no such study" in msg and gone is None:
                    gone = e                     # the next turn reattaches; an outage during that is waited for too
                    continue
                raise

    def _resume_session(self, err):
        """Open a new session on this study from the server's record. Refused if another driver holds the study."""
        hint = (f"Stop this driver and start it again with connect(..., resume='{self.study_id}'): the study is "
                f"on the server's record and continues from there.")
        if self._reattaches >= 20 or not getattr(self, "_create_body", None):
            raise RuntimeError(f"{err}\n{hint}") from None
        print(f"tuner client: the server no longer has this session (it was restarted); reattaching to study "
              f"{self.study_id}", file=sys.stderr, flush=True)
        try:
            r = self._raw("POST", "/v1/studies", dict(self._create_body, resume=self.study_id, reattach=self._session))
        except RuntimeError as e2:
            m2 = str(e2)
            if m2.startswith("cannot reach"):
                raise
            if "resumed by another client" in m2:
                self._lose("this study was resumed by another client and continues there; this driver must stop")
                raise RuntimeError(self._lost) from None
            if "quality-mode problems only" in m2:
                raise RuntimeError(f"{err}\nThe server was restarted and studies of this problem cannot be "
                                   f"continued: start a new study.") from None
            raise RuntimeError(f"{err}\nReattaching did not work: {e2}\n{hint}") from None
        self._reattaches += 1
        self._session = r.get("session") or self.study_id
        if r.get("spent") is not None:
            self._spent_seen = float(r["spent"])
        hb = getattr(self, "_hb_thread", None)
        if hb is not None and not hb.is_alive() and not self._hb_stop.is_set():
            self._start_heartbeat()
        return hint

    def _reattach(self, leaf, body, err):
        """The server answers but has lost this session: it was restarted. The study is on its record, so resume
        it under the same id and carry on. A reading in hand is handed in if the resumed study asks for exactly
        that order again (it does: the order that was in flight is issued again); otherwise the driver is told
        to start over with `resume`."""
        hint = self._resume_session(err)
        if leaf == "session_end":
            return {"ok": True}                  # the resumed study has no session of this driver to end
        nxt = self._raw("POST", f"/v1/studies/{self._session}/next", None)
        if leaf == "next":
            return nxt
        o = nxt.get("order") or {}
        held = getattr(self, "_inflight_kind", None)
        if (nxt.get("done") or nxt.get("trial_number") != body.get("trial_number")
                or int(o.get("ckpt", -1)) != int(body.get("step", -2))
                or (held is not None and (str(o.get("kind")) == "eval_at") != (held == "eval_at"))):
            raise RuntimeError(f"the server was restarted during this work order, and the resumed study does not ask "
                               f"for this checkpoint next (trial {body.get('trial_number')}, checkpoint "
                               f"{body.get('step')}); if the reading had already arrived, it is on record.\n{hint}") from None
        return self._raw("POST", f"/v1/studies/{self._session}/report", body)

    # -- the loop --------------------------------------------------------------------------------
    def optimize(self, objective) -> None:
        """Run the study: fetch each work order from the server, call `objective(trial)` on it and hand
        the result back, until the server says that the study is finished.

        Every decision (which configuration, how far to train it, when to stop) is taken on the server;
        this side only executes work orders. While the objective runs, a background thread tells the
        server every `HEARTBEAT_S` seconds that the driver is alive. If the server does not answer, the
        calls of this loop keep trying for `RECONNECT_S`; if it was restarted, they reattach to the
        study from the server's record (quality-mode problems) and carry on. See `_post`.
        """
        self._start_heartbeat()
        try:
            self._serve(objective)
        finally:
            self._stop_heartbeat()

    #: Seconds between keep-alives while the driver works. The server's limit on silence is hours.
    HEARTBEAT_S = 300.0

    def _start_heartbeat(self) -> None:
        """Tell the server every few minutes that this process is still there. A work order can train for many
        hours without a single request; the server gives up on a driver only after a long SILENCE, and this is
        what breaks the silence. A failed keep-alive is ignored: the next one, or the next reading, will do."""
        import threading
        self._hb_stop = threading.Event()

        def beat():
            gone = 0
            while not self._hb_stop.wait(self.HEARTBEAT_S):
                try:
                    r = self._raw_once("POST", f"/v1/studies/{self._session}/heartbeat", {})
                    gone = 0
                    if r.get("abandoned"):
                        self._lose("this study was resumed by another client and continues there; this driver "
                                   "must stop (two drivers on one study overwrite each other's saved states)")
                        return
                    if r.get("done") and r.get("error"):
                        self._lose(f"the study has stopped on the server: {r['error']}")
                        return
                    if r.get("record_ok") is False and not getattr(self, "record_warned", False):
                        # NOT A REASON TO STOP TRAINING, but the people running the server must know now: results
                        # reported from here on are not on record, so a resume would train them again.
                        self.record_warned = True
                        print("tuner client: WARNING: the server cannot write this study's record any more (its "
                              "disk may be full). The study goes on, but results reported from now on would be "
                              "lost by a server restart. Tell the server's operator.", file=sys.stderr, flush=True)
                except RuntimeError as e:
                    # ONLY THE SERVER'S OWN ANSWER COUNTS, AND ONLY REPEATED: one stray 404 from something in
                    # between (a proxy, a restart in progress) must not end a driver hours into an order.
                    gone = gone + 1 if ("404" in str(e) and "no such study" in str(e)) else 0
                    if gone == 3:
                        # NOT A REASON TO STOP: the driver's work is still good. When it reports, the client
                        # reattaches to the study and hands the reading in.
                        print(f"tuner client: the server no longer has this session (it was restarted); this "
                              f"driver will reattach to study {self.study_id} when it next reports",
                              file=sys.stderr, flush=True)
                except Exception:                                # noqa: BLE001 -- the next one will do
                    pass

        self._hb_thread = threading.Thread(target=beat, daemon=True, name="stagtrace-tuner-heartbeat")
        self._hb_thread.start()

    def _note_taken_over(self, error) -> None:
        """A refusal that says another driver now holds the study sets `lost`, as the keep-alive would."""
        if "resumed by another client" in str(error) and not getattr(self, "_lost", None):
            self._lose("this study was resumed by another client and continues there; this driver must stop")

    def _lose(self, why: str) -> None:
        """The keep-alive learned that this driver's work can no longer count. Say so at once (the driver may
        be hours into an order), and refuse every further call; `study.lost` lets a training loop check."""
        self._lost = why
        print(f"tuner client: {why}", file=sys.stderr, flush=True)

    @property
    def lost(self) -> str | None:
        """None while this driver is the study's driver; otherwise why it is not (the study was resumed by
        another driver, or it stopped on the server). A server restart does not set it: the client reattaches
        by itself. A long training loop can check it between steps."""
        return getattr(self, "_lost", None)

    def _stop_heartbeat(self) -> None:
        ev = getattr(self, "_hb_stop", None)
        if ev is not None:
            ev.set()

    def _serve(self, objective) -> None:
        while True:
            wo = self._post("next")
            if wo.get("done"):
                if wo.get("error"):
                    self._note_taken_over(wo["error"])
                    raise RuntimeError(f"server study failed:\n{wo['error']}")
                # A STUDY THAT NEVER RECEIVED ITS TARGET METRIC HAS MEASURED NOTHING. When the metric
                # is reported under another name than `target_key`, the server has nothing to compare
                # configurations by: it stops after the first few and still returns a recommendation,
                # with no error anywhere. That is a fault in the driver and has to be found in the
                # integration test, so it is raised here rather than returned.
                why = str(wo.get("reason") or "")
                if "no target readings received" in why:
                    raise RuntimeError(
                        f"this study never received its target metric, so nothing could be "
                        f"measured and the search stopped after one cohort.\n  {why}\n"
                        f"  Report it as a SIGNAL at the checkpoints where study.needs_judged_metric(ckpt) is true, e.g. "
                        f"trial.report(ce_loss, step=ckpt, score=my_score).")
                return
            t = _RemoteTrial(self, wo["trial_number"], wo["params"], wo.get("order"),
                             last_step=wo.get("last_step"))
            self.trials.append(t)
            try:
                v = objective(t)
            except TrialPruned:
                t.state = TrialState.PRUNED
                self._post("session_end", {"pruned": True})
                continue
            except Exception:
                t.state = TrialState.FAILED
                try:
                    self._post("session_end", {"pruned": True})
                except Exception:                                # noqa: BLE001
                    pass                    # the driver's own error is the one to show, not this courtesy call's
                raise
            # EVERY DECLARED PARAMETER MUST HAVE BEEN READ. The server draws a WHOLE configuration and
            # names all of it in the recommendation; an objective that reads three of thirteen trains a
            # model that responds to three while the search ranges over thirteen, and the recommended
            # configuration then names ten values that were never applied. Nothing else catches it: a
            # suggest call is only checked for the parameter it asks for, so the run completes and looks
            # correct. Checked when an objective returns, so it is raised at the end of the first
            # session.
            missing = sorted(set(self._space) - t._asked)
            if missing and t._asked:
                raise ValueError(
                    f"the objective read {len(t._asked)} of {len(self._space)} declared knobs and "
                    f"never asked for {missing}. The server drew values for those and will name "
                    f"them in the recommendation, so a model trained without them is not the "
                    f"configuration being scored. Add a suggest_* call for each, or register a "
                    f"problem whose box matches the one being trained.")
            t.value = None if v is None else float(v)
            t.state = TrialState.COMPLETE
            self._post("session_end", {"value": t.value})

    # -- results -----------------------------------------------------------------------------------
    def progress(self) -> dict:
        """A snapshot of the study while it runs or after it (quality-mode problems): the budget and the
        evaluations used, every configuration with its state and its curve, and the checkpoint that would
        be delivered now. Read-only. A second process can read the same with `progress(study_id)`."""
        return self._raw("GET", f"/v1/studies/{self._session}/progress")

    @property
    def recommendation(self) -> dict:
        """The study's answer: `{"params": ..., "readout": ..., "final": ...}`. `params` is the
        recommended configuration and `readout` the server's account of it (for a quality-mode problem
        it names the trial and the checkpoint to deliver).

        `final` is False while the study still runs: the reply is then what the study has so far, not
        its result, and a note goes to stderr. A server that predates the field sends none. If the
        server was restarted, the study is first reattached from the server's record (quality-mode
        problems)."""
        try:
            rec = self._raw("GET", f"/v1/studies/{self._session}/recommendation")
        except RuntimeError as e:
            if not ("404" in str(e) and "no such study" in str(e)):
                raise
            self._resume_session(e)              # the server was restarted: read it from the record
            rec = self._raw("GET", f"/v1/studies/{self._session}/recommendation")
        if rec.get("final") is False:            # an older server sends no `final`: unchanged
            print("tuner client: this study is still running; the recommendation is what it has so far, not "
                  "its result (study.progress() shows where it stands)", file=sys.stderr, flush=True)
        return rec

    @property
    def best_trial(self) -> _RemoteTrial:
        """The completed trial whose objective returned the lowest value. A convenience in Optuna's
        shape; the study's answer is `recommendation`."""
        done = [t for t in self.trials if t.state == TrialState.COMPLETE and t.value is not None]
        if not done:
            raise ValueError("no trial completed")
        return min(done, key=lambda t: t.value)


#: The wire protocol this client speaks and what it supports beyond the first version: `heartbeat` (it tells the
#: server it is alive while the driver trains) and `eval_at` (it passes evaluation-only work orders to the driver).
PROTOCOL = 2
FEATURES = ("heartbeat", "eval_at")


def connect(problem: str, *, seed: int | None = None, target: float | None = None,
            eval_at=None, eval_steps=None, budget: float | None = None,
            tokens_per_run: float | None = None, target_key: str | None = None,
            target_direction: str | None = None, resume: str | None = None,
            eval_budget: int | None = None, dataset_tokens: float | None = None, epochs: float | None = None,
            second_look: int | None = None, stop_on_plateau: bool | None = None,
            noise_aware_delivery: bool | None = None,
            constraints: dict | None = None, target_weights: dict | None = None,
            space: dict | None = None, name: str | None = None,
            server: str | None = None, api_key: str | None = None, timeout: float = 900.0):
    """Open a study on the server (or resume one) and return it as a `RemoteStudy`.

    `problem` is a TEMPLATE such as "quality" (the server holds only the search policy; the caller states the
    search space with `space=`) or the id of a problem registered with its own space. The other arguments
    describe the caller's task. Each is checked on the server against what the problem
    allows, and anything not allowed is refused with its name (`python -m stagtrace.tuner.wire --check` lists
    what each problem allows).

    Connection:
    - `server`, `api_key`: the endpoint and its key; by default `$STAGTRACE_SERVER` and
      `$STAGTRACE_API_KEY`. `timeout`: seconds one HTTP request may take.

    Sizes and budgets (all in tokens):
    - `tokens_per_run`: one STANDARD RUN, the unit the checkpoints are fractions of. In cost mode it is one
      complete training. In quality mode it is the much shorter screening unit; a complete training is then
      `epochs * dataset_tokens`.
    - `budget`: training tokens for the whole study.
    - `dataset_tokens`, `epochs` (quality mode): one pass over the training data, and how many passes a
      complete training makes.
    - `eval_budget` (quality mode): how many times the metrics may be evaluated in total.

    What is judged:
    - `target_weights`: a weighted mix of several reported metrics to maximise (or minimise), e.g.
      `{"accuracy": 0.6, "f1": 0.4}`. Or `target_key`: the name of one reported metric.
    - `target_direction`: "maximize" (a score) or "minimize" (a loss).
    - `constraints` (quality mode): thresholds on other metrics, each with a goal and a hard minimum:
      `{"valid_output": {"goal": 0.97, "min": 0.93}}`. Between goal and min a checkpoint is accepted with a
      deduction from the target; below min it is not delivered. For a metric that must stay low:
      `{"goal": 0.02, "max": 0.05}`. A single hard limit: `{"min": 0.93}`.
    - `target`: an optional threshold on the target metric.

    The study (templates):
    - `space`: the hyperparameters and their ranges, `{name: ("float", low, high, log) | ("int", low, high,
      log) | ("cat", [choices])}`, e.g. `{"learning_rate": ("float", 1e-5, 3e-3, True)}`.
    - `name`: any name for the study, shown in progress and in the record. The study is still addressed by
      its `study_id`.

    Other:
    - `seed`: makes a study reproducible. Without one the server picks a seed; `study.seed` has it.
    - `resume`: the `study_id` of a study to continue, after an interruption or with a larger budget. Pass
      every other argument as before.
    - `second_look` (quality mode, optional): evaluations kept back to read the best checkpoints a second time,
      on other records.
    - `stop_on_plateau` (quality mode, optional): let the study end before its budget is spent once the server
      detects that the target has saturated. The rest of the budget is left unspent (the result says "plateau");
      a larger budget on resume lets the study go on. Needs a budget of about one and a half complete trainings
      or more. Off by default: the study uses its whole budget.
    - `noise_aware_delivery` (quality mode, optional): the server takes the measured noise of the evaluation
      into account when it chooses the delivered checkpoint. Needs the `per_doc=` scores sent with every
      evaluated report (without them nothing changes). Off by default.
    - `eval_at` (fractions of a standard run) or `eval_steps` (checkpoint indices): where the judged metric is
      produced, cost mode only.
    """
    url = server or os.environ.get("STAGTRACE_SERVER")
    if not url:
        raise ValueError("connect() needs the endpoint: pass server='https://...' or set "
                         "$STAGTRACE_SERVER. This is a connection detail, not a search setting.")
    extra = {k: v for k, v in (("seed", seed), ("target", target)) if v is not None}
    if target_key is not None:
        # WHICH REPORTED METRIC DECIDES THE SEARCH. A driver may report as many as it likes:
        # `report(value, step, **signals)` takes any names and each is recorded per checkpoint, but
        # exactly ONE is optimised on, and this names it. `target` is the threshold on THAT metric, so
        # the two normally change together.
        #
        # ANY name is accepted, including one the problem does not list: which score to optimise is the
        # caller's decision, and `study.metrics` is a hint, not a gate. The price of that freedom is
        # that a name nothing reports cannot be caught when connecting; such a study stops early with
        # "never received its target metric" instead of spending the budget.
        extra["target_key"] = str(target_key)
    if target_direction is not None:
        # "minimize" (a loss) or "maximize" (a score), ON THE TARGET METRIC. It changes the direction
        # of one comparison and nothing about what is searched.
        if str(target_direction) not in ("minimize", "maximize"):
            raise ValueError(f"target_direction must be 'minimize' or 'maximize', got "
                             f"{target_direction!r}")
        extra["target_direction"] = str(target_direction)
    if tokens_per_run is not None:
        # ONE STANDARD RUN, in tokens: the unit the checkpoints are fractions of. Cost mode: one complete
        # training. Quality mode: the screening unit (a complete training is epochs * dataset_tokens).
        # Stated by the caller, because only the training stack can measure it.
        extra["full_run_cost"] = float(tokens_per_run)
        extra["full_run"] = float(tokens_per_run)
    if budget is not None:
        # THE TOTAL FOR THE WHOLE STUDY, in the same unit: trying configurations AND training the
        # recommended one completely. All-inclusive on purpose: it is what the caller pays. (With
        # `eval_budget` it counts training tokens, and the evaluations have a budget of their own.)
        extra["total_budget"] = float(budget)
    if eval_at is not None:
        # WHERE THE JUDGED METRIC IS PRODUCED, as FRACTIONS of one complete run: `(0.5, 1.0)` is
        # halfway and at the end. Fractions only -- a token count is refused by name, because the
        # same count is a different depth for every caller and would move silently whenever
        # tokens_per_run was re-measured. A depth that is not already a checkpoint is ADDED as one
        # (a judged reading can only be taken where training pauses) and `study.description` says
        # so; nothing is ever moved to a nearby depth quietly.
        extra["eval_at"] = ([float(eval_at)] if isinstance(eval_at, (int, float))
                            else [float(x) for x in eval_at])
    if eval_budget is not None:
        # HOW MANY TIMES THE JUDGED METRIC MAY BE EVALUATED IN TOTAL (quality-mode problems that allow it): a
        # budget of its own beside `budget`, which then counts training tokens. The study spends the
        # evaluations where they decide most and ends when they are used up; `study.eval_steps` says which
        # checkpoints need one.
        if int(eval_budget) != eval_budget or int(eval_budget) < 1:
            raise ValueError(f"eval_budget is a whole number of evaluations, at least 1; got {eval_budget!r}")
        extra["max_evals"] = int(eval_budget)
    if second_look is not None:
        # A SECOND LOOK AT THE BEST CHECKPOINTS (quality-mode problems that allow it). That many evaluations of
        # `eval_budget` are kept back; when the search has ended, the best checkpoints are evaluated once more
        # and the best average of the two readings is delivered. Those orders arrive with kind "eval_at": the
        # driver loads the kept checkpoint and evaluates it ON OTHER RECORDS than the first time (the same
        # records would return the same number and tell nothing new).
        if isinstance(second_look, bool) or int(second_look) != second_look or int(second_look) < 0:
            raise ValueError(f"second_look is a whole number of evaluations, 0 or more; got {second_look!r}")
        if eval_budget is None:
            raise ValueError("second_look needs eval_budget: the second looks are taken out of it")
        extra["second_look"] = int(second_look)
    if stop_on_plateau is not None:
        # END THE STUDY WHEN ITS TARGET HAS SATURATED (quality-mode templates that allow it). The detection is the
        # server's; this only switches it on. The study then ends and reports the rest of the budget unspent.
        # Off by default: it uses its whole budget.
        if not isinstance(stop_on_plateau, bool):
            raise ValueError(f"stop_on_plateau is True or False; got {stop_on_plateau!r}")
        extra["plateau_stop"] = stop_on_plateau
    if noise_aware_delivery is not None:
        # NOISE-AWARE DELIVERY (quality-mode templates that allow it): needs `per_doc=` with every evaluated
        # report. The server then takes the measured noise of the evaluation into account when it chooses the
        # delivered checkpoint; nothing about training changes.
        if not isinstance(noise_aware_delivery, bool):
            raise ValueError(f"noise_aware_delivery is True or False; got {noise_aware_delivery!r}")
        extra["noise_aware_delivery"] = noise_aware_delivery
    if constraints is not None:
        # THRESHOLDS ON OTHER REPORTED METRICS (quality-mode problems that allow it): `{"valid_output": {"min": 0.97},
        # "consistency": {"min": 0.95}}`. The study maximises the target among checkpoints that meet them, and
        # says in its result whether the delivered checkpoint does. Every evaluated checkpoint must then
        # report all of these metrics next to the target.
        # A threshold may have two levels, `{"goal": 0.97, "min": 0.93}`: at 0.97 and above nothing is
        # deducted; between the two the checkpoint is accepted with a deduction from the target; below 0.93
        # it is not delivered. (For an upper bound: `{"goal": 0.02, "max": 0.05}`.)
        for k, v in constraints.items():
            if not isinstance(v, (dict, list, tuple)):
                raise ValueError(f"constraint on {k!r}: say which side the threshold is on, "
                                 f"{{'min': {v!r}}} or {{'max': {v!r}}}")
        extra["constraints"] = {str(k): (dict(v) if isinstance(v, dict) else list(v)) for k, v in constraints.items()}
    if target_weights is not None:
        # A TARGET MADE OF SEVERAL REPORTED METRICS: `{"accuracy": 0.5, "f1": 0.5}` maximises their
        # weighted sum in place of the single `target_key`.
        extra["target_weights"] = {str(k): float(v) for k, v in target_weights.items()}
        if target_key is not None:
            # BOTH WERE PASSED: the weights are the target. Not refused (an existing driver may do it), but said.
            print(f"tuner client: both target_key={str(target_key)!r} and target_weights were passed: the weights "
                  f"are the target, target_key is not judged by (study.objective says what is)",
                  file=sys.stderr, flush=True)
    if space is not None:
        # THE SEARCH SPACE, stated by the caller for a template problem; checked on the server.
        extra["search_space"] = {str(k): (list(v) if isinstance(v, (list, tuple)) else v) for k, v in dict(space).items()}
    if name is not None:
        extra["name"] = str(name)
    if dataset_tokens is not None:
        # ONE PASS OVER THE TRAINING DATA, IN TOKENS (quality-mode problems that allow it). It places a
        # checkpoint at the end of every pass and bounds how many passes a configuration may train.
        extra["epoch_tokens"] = float(dataset_tokens)
    if epochs is not None:
        # HOW MANY PASSES OVER THE DATA A COMPLETE TRAINING IS (quality-mode problems that allow it). With
        # `dataset_tokens` it is the most any one configuration trains: `epochs * dataset_tokens` tokens.
        try:
            ok = not isinstance(epochs, (bool, str)) and float(epochs) > 0 and float(epochs) != float("inf")
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"epochs is the number of passes of a complete training, > 0; got {epochs!r}")
        if dataset_tokens is None:
            raise ValueError("epochs needs dataset_tokens: the two together say how long a complete training is")
        extra["max_epochs"] = float(epochs)
    if resume is not None:
        # CONTINUE AN INTERRUPTED STUDY (quality-mode problems). `resume` is the `study_id` of a study
        # whose driver stopped before the study finished. (A driver that is still running needs none of
        # this: after a server restart or outage it reattaches to its study by itself.) Pass the same
        # problem and run size as before, with the key that opened the study; the seed is taken from the
        # interrupted study. `budget` and `eval_budget` may be the same or larger, not smaller. The
        # server rebuilds the study's exact state from its own record and continues it UNDER THE SAME
        # `study_id`, so saved states stamped with it are found again. The order that was in flight when
        # the study stopped is issued again.
        extra["resume"] = str(resume)
    if eval_steps is not None:
        # THE EVALUATION SCHEDULE AS CHECKPOINT INDICES (1-based, the form `plan()` yields), for a caller
        # that prefers them to the fractions of `eval_at`. The judged metric is typically expensive, so
        # the checkpoints at which it is paid for are the caller's decision.
        extra["target_rungs"] = [int(x) for x in eval_steps]
    return RemoteStudy(url, problem=problem, api_key=api_key or os.environ.get("STAGTRACE_API_KEY"),
                       timeout=float(timeout), **extra)


def progress(study_id: str, *, server: str | None = None, api_key: str | None = None, timeout: float = 60.0) -> dict:
    """Read a study's progress from any process, without joining or disturbing it (quality-mode problems).

    `study_id` is what `study.study_id` holds in the driver. Only the API key that opened the study can read
    it. The result has `study` (budget and evaluations used, whether it is still running), `configurations`
    (each with `state`, `trained_tokens`, `still_rising` and its `checkpoints`: tokens, the cheap signal and,
    where evaluated, the target, every reported metric and whether it is accepted) and `best_so_far` (the
    result as it would be delivered now)."""
    base = (server or os.environ.get("STAGTRACE_SERVER") or "").rstrip("/")
    if not base:
        raise ValueError("no server: pass server=... or set STAGTRACE_SERVER")
    key = api_key if api_key is not None else os.environ.get("STAGTRACE_API_KEY")
    req = urllib.request.Request(f"{base}/v1/studies/{study_id}/progress")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:600]
        raise RuntimeError(f"server {e.code} on GET progress of {study_id}: {detail}") from None


def format_progress(pr: dict, top: int = 6) -> str:
    """`progress(...)` as text: one line for the study, then the `top` most-trained configurations with their
    curves (tokens in millions: target, `*` where the checkpoint is not accepted)."""
    if pr.get("error"):
        return f"no progress: {pr['error']}"
    # A FIELD THAT IS NOT THERE PRINTS AS "?" (a server of another version, a snapshot cut short): a watcher gets
    # what there is instead of the name of the missing key.
    def num(x, spec, scale=1.0):
        return format(x / scale, spec) if isinstance(x, (int, float)) and not isinstance(x, bool) else "?"

    st, lines = (pr.get("study") or {}), []
    ev = f"{st.get('evals', '?')}" + (f" of {st['max_evals']}" if st.get("max_evals") is not None else "")
    lines.append(f"study {st.get('study_id', '?')}" + (f" ({st['name']})" if st.get("name") else "")
                 + f"  {'running' if st.get('running') else 'ended'}  "
                 f"phase {st.get('phase', '?')}  tokens {num(st.get('spent_tokens'), '.1f', 1e6)}M of "
                 f"{num(st.get('budget_tokens'), '.1f', 1e6)}M  "
                 f"evaluations {ev}  configurations {st.get('width', '?')}")
    if st.get("record_ok") is False:
        lines.append("WARNING: the server cannot write this study's record; it cannot be resumed from here")
    if st.get("error"):
        lines.append(f"stopped: {st['error']}")
    elif st.get("hours_left_at_most") is not None:
        lines.append(f"at most {st['hours_left_at_most']:.1f} h left at this session's pace "
                     f"({st.get('session_hours', 0):.1f} h so far); last request from the driver "
                     f"{st.get('silent_seconds', 0):.0f} s ago")
    lines.append(f"objective: {st.get('objective', '?')}")
    cs = sorted(pr.get("configurations") or [], key=lambda c: -(c.get("trained_tokens") or 0.0))
    for c in cs[:top]:
        pts = [f"{num(q.get('tokens'), 'g', 1e6)}M: {q['target']:.3f}" + ("" if q.get("feasible", True) else "*")
               for q in (c.get("checkpoints") or []) if isinstance(q.get("target"), (int, float))]
        rise = {True: ", rising", False: ", not rising"}.get(c.get("still_rising"), "")
        lines.append(f"  trial {str(c.get('trial_number', '?')):<3s} {c.get('state', '?')}{rise}, "
                     f"{num(c.get('trained_tokens'), 'g', 1e6)}M tokens   "
                     + ("   ".join(pts) if pts else "(not evaluated yet)"))
    if len(cs) > top:
        lines.append(f"  ... and {len(cs) - top} more configuration(s)")
    ro = (pr.get("best_so_far") or {}).get("readout") or {}
    if ro.get("trial_number") is not None:
        acc = "" if ro.get("feasible") is None else (", accepted" if ro["feasible"] else ", NOT accepted")
        low = f" (cautious estimate {ro['cautious']:.3f})" if ro.get("cautious") is not None else ""
        lines.append(f"best so far: trial {ro['trial_number']} at checkpoint {ro.get('ckpt', '?')} "
                     f"({num(ro.get('tokens'), 'g', 1e6)}M tokens), target {num(ro.get('judged'), '.3f')}{low}{acc}; "
                     f"its curve: {ro.get('saturation')}")
    else:
        lines.append("best so far: nothing evaluated yet")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
# `python -m stagtrace.tuner.wire --check`: the first thing to run, before any training.
#
# It answers the three questions that are otherwise answered by a failed training run: is the endpoint
# reachable, is the key accepted, and which problems will it run. `--progress <study_id>` prints where a
# study stands. Kept in this module so that the standard-library-only client is self-sufficient: no
# extra script to ship, nothing to install.

def _main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m stagtrace.tuner.wire",
                                 description="check an optimisation endpoint and list what it will run")
    ap.add_argument("--check", action="store_true", help="reach the endpoint and list its problems")
    ap.add_argument("--progress", metavar="STUDY_ID", help="print where a running or finished study stands")
    ap.add_argument("--server", default=os.environ.get("STAGTRACE_SERVER"))
    ap.add_argument("--api-key", default=os.environ.get("STAGTRACE_API_KEY"))
    a = ap.parse_args(argv)
    if not a.server:
        print("set STAGTRACE_SERVER (and STAGTRACE_API_KEY), or pass --server", file=sys.stderr)
        return 2
    if a.progress:
        try:
            print(format_progress(progress(a.progress, server=a.server, api_key=a.api_key)))
        except Exception as e:                                   # noqa: BLE001
            print(f"⛔ {e}", file=sys.stderr)
            return 1
        return 0
    base = a.server.rstrip("/")
    for path, need_key in (("/v1/health", False), ("/v1/problems", True)):
        req = urllib.request.Request(base + path)
        if a.api_key and need_key:
            req.add_header("X-API-Key", a.api_key)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:                                                 # the server's own reason (a broken registry names
                why = e.read().decode(errors="replace")[:600]    # the file): kept, except for the 401, which says it
            except Exception:                                    # noqa: BLE001
                why = ""
            print(f"⛔ {path}: HTTP {e.code}"
                  + ("  -- the API key was rejected or missing" if e.code == 401 else (f": {why}" if why else "")),
                  file=sys.stderr)
            return 1
        except Exception as e:                                   # noqa: BLE001
            print(f"⛔ cannot reach {base}{path}: {e}", file=sys.stderr)
            return 1
        if path == "/v1/health":
            print(f"endpoint {base}  reachable, auth={'on' if body.get('auth') else 'off'}")
        else:
            ps = body.get("problems") or []
            print(f"{len(ps)} problem(s) this endpoint will run:")
            for p in ps:
                print(f"  {p['id']:24s} judged on {p.get('target_key','?')!r}"
                      f"   the caller may set {sorted(set(p.get('client_may_set') or []) | {'seed'})}")
                if p.get("kind"):                                # a server that predates the field: nothing printed
                    if p.get("budget_registered"):
                        b, u = p.get("budget"), p.get("tokens_per_run")
                        size = (f"budget registered ({b:,.0f} tokens, {u:,.0f} per standard run)"
                                if isinstance(b, (int, float)) and isinstance(u, (int, float)) else "budget registered")
                    else:
                        size = "no budget registered: pass " + " and ".join(p.get("must_pass") or ["budget"])
                    print(f"  {'':24s} {p['kind']}; {size}")
    print("\n✅ transport and key are good. Next: python examples/integration_test.py")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_main())
