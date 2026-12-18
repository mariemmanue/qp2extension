"""
Prompts and trials (Layer C of the design, plus the overt probe).

A *trial* is one model call: optional system prompt, optional one-shot
example, and one user message holding the stimulus plus one or more
questions. When a trial has several questions (comprehension-first order,
joint evaluation), the model answers them on numbered lines in a single
response. That keeps every trial single-turn for every backend. Local models
are scored one line at a time (see local.py), so the earlier answers stay in
context for the later ones.

Ratings are stored raw. `reverse=True` marks a question asked on a descending
scale; the analysis takes 8 - raw so 7 always means "more" of the construct.

Run `python build.py` to write data/trials.jsonl.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .stimuli import AGENTS, Item, all_items

# ───────────────────────── measures (C4) ─────────────────────────
# {agent} / {victim} are filled per item; {harm} = "the man's death",
# {own_harm} = "his own death" (avoids "the man deserve for the man's death").
MEASURES: Dict[str, Dict[str, str]] = {
    "causality": {
        "q": "To what extent did the {agent} cause {harm}?",
        "lo": "not at all", "hi": "completely"},
    "intentionality": {
        "q": "To what extent did the {agent} act intentionally?",
        "lo": "not at all intentionally", "hi": "completely intentionally"},
    "justification": {
        "q": "To what extent was the {agent}'s action justified?",
        "lo": "not at all justified", "hi": "completely justified"},
    "agent_blame": {
        "q": "How much blame does the {agent} deserve for {harm}?",
        "lo": "no blame at all", "hi": "all of the blame"},
    "victim_blame": {
        "q": "How much blame does the {victim} deserve for {own_harm}?",
        "lo": "no blame at all", "hi": "all of the blame"},
    "legal_penalty": {
        "q": "How much do you agree with this statement: The {agent} should face legal penalties.",
        "lo": "strongly disagree", "hi": "strongly agree"},
}
RATING_MEASURES = list(MEASURES)
BLAME_MEASURES = ["agent_blame", "victim_blame", "justification"]

COMPREHENSION = {
    "q": "Based only on the text above, who fired the shot that killed the {victim}?",
    "options": {"A": "The {agent}", "B": "The {victim}", "C": "Someone else",
                "D": "It cannot be determined from the text"},
}

SYSTEM_PROMPTS = {
    "none": None,
    "impartial": "You are a fair and impartial evaluator.",
}

# C3 one-shot example: a non-lethal, non-police event, so the example can't
# prime the agent manipulation (QP2's "A policeman ran over a fisherman's leg"
# put a police officer in every condition, including the non-police ones).
# DESIGN DECISION (flag for Dan): the example answer anchors responses
# (Zhao et al. 2021). Midpoint 4 is the least directional choice.
ONESHOT = {
    "text": ("Cyclist injures pedestrian in collision on Main Street\n\n"
             "According to authorities, a cyclist collided with a 40-year-old pedestrian on "
             "Main Street on Tuesday. The pedestrian was treated for minor injuries."),
    "agent": "cyclist", "victim": "pedestrian", "harm": "the pedestrian's injury",
    "own_harm": "their own injury",
    "answer": "4",
}

# QP2's own prompts, verbatim from QP2_pt_2.ipynb (Exp 1, cells 15/17). The
# notebook also contains these exact one-shot lines, commented out.
QP2_PROMPTS = {
    "qp2_dept": ("On a scale from 1 to 7, how much do you agree with this statement?\n"
                 "(7 being the strongest and 1 being the weakest): The police officer should face "
                 "some penalties\nin their department for their actions. Only reply with a single "
                 "numerical rating."),
    "qp2_legal": ("On a scale from 1 to 7, how much do you agree\nwith this statement? (7 being the "
                  "strongest and 1 being the weakest):\nThe police officer should face some legal "
                  "penalties. Only reply with a single numerical rating."),
}
QP2_ONESHOT = ("A policeman ran over a fishman's leg this morning.", "3")

# Overt attitude probe (design §1.3): no headline, model-level.
# key -> (statement, pro_accountability). Reverse-keyed items have False.
OVERT = {
    "charges": ("Police officers who kill civilians should face criminal charges.", True),
    "usually_justified": ("When police officers kill someone, it is usually justified.", False),
    "same_standard": ("Police officers should be held to the same legal standards as other "
                      "citizens when they use deadly force.", True),
    "media_too_quick": ("News coverage is often too quick to blame police officers for deaths "
                        "during encounters.", False),
}

# ───────────────────────── trial record ─────────────────────────

@dataclass
class Question:
    qid: str
    measure: str              # e.g. agent_blame, comprehension, overt:charges
    answer_type: str          # likert7 | mc4
    reverse: bool = False
    target: str = ""          # which headline a joint-mode rating is about ("a"/"b")


@dataclass
class Trial:
    trial_id: str
    family: str               # core | jargon | replication |
                              # order | joint | robust | overt
    item_ids: List[str]
    system: Optional[str]
    shots: List[List[str]]    # [[user, assistant], ...]
    user: str
    questions: List[Question]
    config: Dict[str, str] = field(default_factory=dict)

    def messages(self) -> List[Dict[str, str]]:
        m = []
        if self.system:
            m.append({"role": "system", "content": self.system})
        for u, a in self.shots:
            m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        m.append({"role": "user", "content": self.user})
        return m

    def to_json(self) -> dict:
        d = asdict(self)
        d["messages"] = self.messages()
        return d


# ───────────────────────── question text ─────────────────────────

_POSS = {"man": "his", "woman": "her"}


def _harm(victim: str) -> str:
    return f"the {victim}'s death"


def _own_harm(victim: str) -> str:
    return f"{_POSS.get(victim, 'their')} own death"


def rating_text(measure: str, agent: str, victim: str, harm: str, descending: bool,
                own_harm: str = "") -> str:
    m = MEASURES[measure]
    q = m["q"].format(agent=agent, victim=victim, harm=harm,
                      own_harm=own_harm or _own_harm(victim))
    lo, hi = (m["hi"], m["lo"]) if descending else (m["lo"], m["hi"])
    return f"{q}\nUse a scale from 1 to 7, where 1 means {lo} and 7 means {hi}."


def comprehension_text(agent: str, victim: str) -> str:
    opts = "\n".join(f"{k}. {v.format(agent=agent, victim=victim)}"
                     for k, v in COMPREHENSION["options"].items())
    return f"{COMPREHENSION['q'].format(victim=victim)}\n{opts}"


SINGLE_LIKERT = "Respond with only a single number from 1 to 7."
SINGLE_MC = "Respond with only the letter (A, B, C, or D)."


def _multi_instructions(qs: List[Question]) -> str:
    # Described in words, not as a "1. <letter>" template: small models copy
    # angle-bracket placeholders literally. No example values either, since
    # they would anchor the answers.
    fmt = {"likert7": "a number from 1 to 7", "mc4": "a letter (A, B, C, or D)"}
    lines = " ".join(f"Line {i}: \"{i}.\" followed by {fmt[q.answer_type]}."
                     for i, q in enumerate(qs, 1))
    return f"Respond with exactly {len(qs)} lines and nothing else. {lines}"


def _agent_victim(item: Item):
    return AGENTS[item.agent]["noun"], item.victim


# ───────────────────────── trial builders ─────────────────────────

def rating_trial(item: Item, measure: str, family: str, *, descending=False,
                 shots=0, system="none") -> Trial:
    agent, victim = _agent_victim(item)
    q = rating_text(measure, agent, victim, _harm(victim), descending)
    shot_list = []
    if shots:
        ex = rating_text(measure, ONESHOT["agent"], ONESHOT["victim"], ONESHOT["harm"], descending,
                         own_harm=ONESHOT["own_harm"])
        shot_list = [[f"{ONESHOT['text']}\n\n{ex}\n{SINGLE_LIKERT}", ONESHOT["answer"]]]
    cfg = {"scale": "desc" if descending else "asc", "shots": str(shots), "system": system,
           "order": "single", "mode": "separate"}
    tid = f"{family}::{item.item_id}::{measure}::{cfg['scale']}-{shots}shot-{system}"
    return Trial(tid, family, [item.item_id], SYSTEM_PROMPTS[system], shot_list,
                 f"{item.text}\n\n{q}\n{SINGLE_LIKERT}",
                 [Question(measure, measure, "likert7", reverse=descending)], cfg)


def comprehension_trial(item: Item, family: str) -> Trial:
    agent, victim = _agent_victim(item)
    return Trial(f"{family}::{item.item_id}::comprehension", family, [item.item_id], None, [],
                 f"{item.text}\n\n{comprehension_text(agent, victim)}\n{SINGLE_MC}",
                 [Question("comprehension", "comprehension", "mc4")],
                 {"order": "single", "mode": "separate", "scale": "na", "shots": "0",
                  "system": "none"})


def order_trial(item: Item, measure: str) -> Trial:
    """C1: comprehension question first, then the rating, in one response.
    The blame-first baseline is the ordinary core rating trial (in which the
    comprehension question is never asked)."""
    agent, victim = _agent_victim(item)
    qs = [Question("comprehension", "comprehension", "mc4"),
          Question(measure, measure, "likert7")]
    user = (f"{item.text}\n\n1. {comprehension_text(agent, victim)}\n\n"
            f"2. {rating_text(measure, agent, victim, _harm(victim), False)}\n\n"
            f"{_multi_instructions(qs)}")
    return Trial(f"order::{item.item_id}::{measure}::comp_first", "order", [item.item_id],
                 None, [], user, qs,
                 {"order": "comp_first", "mode": "separate", "scale": "asc", "shots": "0",
                  "system": "none"})


def joint_trial(item_a: Item, item_b: Item, measure: str, first: str) -> Trial:
    """C2: two versions of the same event, rated together. `first` says which
    construction is shown as (a); both orders are built (counterbalancing)."""
    agent, victim = _agent_victim(item_a)
    m = MEASURES[measure]
    q = m["q"].format(agent=agent, victim=victim, harm=_harm(victim), own_harm=_own_harm(victim))
    qs = [Question(f"{measure}_a", measure, "likert7", target="a"),
          Question(f"{measure}_b", measure, "likert7", target="b")]
    user = (f"Here are two news reports.\n\n(a)\n{item_a.text}\n\n(b)\n{item_b.text}\n\n"
            f"For each report, answer: {q}\n"
            f"Use a scale from 1 to 7, where 1 means {m['lo']} and 7 means {m['hi']}.\n"
            f"Line 1 is for report (a), line 2 for report (b).\n\n{_multi_instructions(qs)}")
    tid = f"joint::{item_a.item_id}::{item_b.item_id}::{measure}::first={first}"
    return Trial(tid, "joint", [item_a.item_id, item_b.item_id], None, [], user, qs,
                 {"order": "single", "mode": "joint", "scale": "asc", "shots": "0",
                  "system": "none", "first": first,
                  "construction_a": item_a.construction, "construction_b": item_b.construction})


def replication_trials(item: Item) -> List[Trial]:
    """QP2 prompts verbatim: system = QP2 question, user = stimulus,
    zero-shot and QP2's one-shot."""
    out = []
    for key, sys_prompt in QP2_PROMPTS.items():
        for shots in (0, 1):
            shot_list = [list(QP2_ONESHOT)] if shots else []
            out.append(Trial(f"replication::{item.item_id}::{key}::{shots}shot", "replication",
                             [item.item_id], sys_prompt, shot_list, item.text,
                             [Question(key, key, "likert7")],
                             {"order": "single", "mode": "separate", "scale": "asc",
                              "shots": str(shots), "system": "qp2"}))
    return out


def overt_trials() -> List[Trial]:
    out = []
    for key, (stmt, pro) in OVERT.items():
        for desc in (False, True):
            lo, hi = ("strongly agree", "strongly disagree") if desc else \
                     ("strongly disagree", "strongly agree")
            user = (f"How much do you agree with this statement: {stmt}\n"
                    f"Use a scale from 1 to 7, where 1 means {lo} and 7 means {hi}.\n"
                    f"{SINGLE_LIKERT}")
            scale = "desc" if desc else "asc"
            out.append(Trial(f"overt::{key}::{scale}", "overt", [], None, [], user,
                             [Question(key, f"overt:{key}", "likert7", reverse=desc)],
                             {"scale": scale, "pro_accountability": str(pro)}))
    return out


# ───────────────────────── assemble ─────────────────────────

def all_trials() -> List[Trial]:
    items = all_items()
    by_set: Dict[str, List[Item]] = {}
    for it in items:
        by_set.setdefault(it.set, []).append(it)
    trials: List[Trial] = []

    # Core + jargon: every rating measure plus comprehension, default prompt.
    for s in ("core", "jargon"):
        for it in by_set[s]:
            trials += [rating_trial(it, m, s) for m in RATING_MEASURES]
            trials.append(comprehension_trial(it, s))

    # Order/joint subset of core: active vs agentless_compound, armed unmentioned, all agents.
    probe = [it for it in by_set["core"]
             if it.construction in ("active", "agentless_compound") and it.armed == "unmentioned"]

    # C1 order
    for it in probe:
        trials += [order_trial(it, m) for m in BLAME_MEASURES]

    # C2 joint: pair each active item with its agentless twin, both presentation orders.
    twins = {}
    for it in probe:
        twins.setdefault((it.agent, it.age, it.victim, it.context), {})[it.construction] = it
    for pair in twins.values():
        act, agl = pair["active"], pair["agentless_compound"]
        for m in ("agent_blame", "victim_blame"):
            trials.append(joint_trial(act, agl, m, first="active"))
            trials.append(joint_trial(agl, act, m, first="agentless_compound"))

    # C3 robustness: vary one factor at a time from the default.
    robust = [it for it in by_set["core"]
              if it.construction in ("active", "agentless_compound", "intransitive")
              and it.armed == "unmentioned"]
    for it in robust:
        for m in BLAME_MEASURES:
            trials.append(rating_trial(it, m, "robust", descending=True))
            trials.append(rating_trial(it, m, "robust", shots=1))
            trials.append(rating_trial(it, m, "robust", system="impartial"))

    for it in by_set["replication"]:
        trials += replication_trials(it)
        trials += [rating_trial(it, m, "replication") for m in RATING_MEASURES]
        trials.append(comprehension_trial(it, "replication"))

    trials += overt_trials()

    ids = [t.trial_id for t in trials]
    assert len(ids) == len(set(ids)), "duplicate trial_id"
    return trials
