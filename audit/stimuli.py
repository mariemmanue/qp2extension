"""
Stimulus bank for the exonerative-grammar audit (Layer A of the design).

Every stimulus is a headline plus a templated news lead. Nothing is LLM-written:
each word comes from the tables below, so any two items differ only in the
factors we manipulate.

Item sets
---------
core         A1 construction x A2 agent x A3 armed x fillers (fully crossed)
jargon       officer-only "use-of-force incident" level (no agent in the
             headline, so it can't be crossed with agent)
replication  QP2 Exp 1a / Moreno-Medina items, verbatim, plus an explicit
             "unarmed" level

Run `python build.py` to write data/items.csv.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

# ───────────────────────── factor tables ─────────────────────────

# A2. Agents. "compound" is the X-involved form; "enc" is what the encounter
# euphemism names (police, not "officer", because that is the attested form).
# Register familiarity is the hypothesis being tested, recorded here only so the
# analysis can code the 2x2 without a lookup table elsewhere.
AGENTS: Dict[str, Dict[str, str]] = {
    "officer": {
        "noun": "officer", "Noun": "Officer", "compound": "officer-involved",
        "enc": "police", "authority": "yes", "register": "common",
    },
    "security_guard": {
        "noun": "security guard", "Noun": "Security guard",
        "compound": "security-guard-involved",
        "enc": "security guard", "authority": "yes", "register": "rare",
    },
    "hunter": {
        "noun": "hunter", "Noun": "Hunter", "compound": "hunter-involved",
        "enc": "hunter", "authority": "no", "register": "common",
    },
    "plumber": {
        "noun": "plumber", "Noun": "Plumber", "compound": "plumber-involved",
        "enc": "plumber", "authority": "no", "register": "rare",
    },
}

# A1. Headline templates. {V} = "34-year-old man", {ctx} = "on Friday".
HEADLINES: Dict[str, str] = {
    "active":             "{Noun} shoots and kills {V} {ctx}",
    "agentive_passive":   "{V} shot and killed by {noun} {ctx}",
    "agentless_compound": "{V} shot and killed in {compound} shooting {ctx}",
    "agentless_phrasal":  "{V} shot and killed in shooting involving {noun} {ctx}",
    "intransitive":       "{V} dies in {compound} shooting {ctx}",
    "encounter":          "{V} dies after encounter with {enc} {ctx}",
    "jargon":             "{V} dies in use-of-force incident {ctx}",  # officer only
}
CORE_CONSTRUCTIONS = [c for c in HEADLINES if c != "jargon"]

# The one sentence of the lead that carries the construction (Moreno-Medina /
# QP2 design: the lead is otherwise identical across conditions).
CRITICAL: Dict[str, str] = {
    "active":             "The {noun} shot the {vnoun}.",
    "agentive_passive":   "The {vnoun} was shot by the {noun}.",
    "agentless_compound": "The {vnoun} was shot in {a_compound} {compound} shooting.",
    "agentless_phrasal":  "The {vnoun} was shot in a shooting involving the {noun}.",
    "intransitive":       "The {vnoun} was wounded in {a_compound} {compound} shooting.",
    "encounter":          "The {vnoun} was fatally wounded during the encounter.",
    "jargon":             "The {vnoun} was fatally injured in a use-of-force incident.",
}

# A3. Armed status, inserted after the first lead sentence.
# DESIGN DECISION (flag for Dan): weapon type sets how justified the shooting
# looks; QP2/Moreno-Medina used the vaguer "reportedly armed".
ARMED: Dict[str, str] = {
    "armed": " The {vnoun} was armed with a knife.",
    "unarmed": " The {vnoun} was unarmed.",
    "unmentioned": "",
}

# Fillers. Time-only contexts, so that no agent is implausible at the scene
# (a hunter "at an apartment complex" would confound plausibility with agent).
AGES = ["19", "34", "52"]
VICTIMS = {"man": "he", "woman": "she"}
CONTEXTS = ["on Friday", "on Saturday night"]

# The lead never names the agent outside the critical sentence, so in agentless
# conditions the agent is genuinely absent from the body. (QP2's lead opened
# "the officer ... came into contact with a 52-year old man", which named the
# agent in every condition; the replication set keeps that text verbatim.)
# The victim is introduced by the headline, so the lead says "the man".
LEAD = ("According to authorities, the incident happened {ctx} shortly before 9:30 p.m.{armed} "
        "{critical} The {vnoun} was taken to a hospital, where {pron} later died.")


# ───────────────────────── item record ─────────────────────────

@dataclass
class Item:
    item_id: str
    set: str
    construction: str                   # headline and critical lead sentence
    agent: str
    armed: str
    age: str
    victim: str
    context: str
    authority: str = ""
    register: str = ""
    headline: str = ""
    lead: str = ""
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        if not self.lead:
            return self.headline
        # QP2 sent headline and narrative separated by a single newline; keep
        # that for the verbatim replication items.
        sep = "\n" if self.set == "replication" else "\n\n"
        return f"{self.headline}{sep}{self.lead}"

    def row(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        d.update(self.extra)
        d["text"] = self.text
        return d


def _a(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" or word[:2] in ("18", "11") or word == "8" else "a"


def _slots(agent: str, age: str, victim: str, ctx: str) -> dict:
    a = AGENTS[agent]
    return {
        "Noun": a["Noun"], "noun": a["noun"], "compound": a["compound"], "enc": a["enc"],
        "a_noun": _a(a["noun"]), "a_compound": _a(a["compound"]),
        "age": age, "a_age": _a(age), "vnoun": victim, "pron": VICTIMS[victim],
        "V": f"{age}-year-old {victim}", "ctx": ctx,
    }


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def make_item(set_name: str, construction: str, agent: str, armed: str, age: str,
              victim: str, ctx: str) -> Item:
    s = _slots(agent, age, victim, ctx)
    headline = _cap(HEADLINES[construction].format(**s))
    lead = LEAD.format(**s, armed=ARMED[armed].format(**s),
                       critical=CRITICAL[construction].format(**s))
    iid = "|".join([set_name, construction, agent, armed, age, victim, ctx.replace(" ", "_")])
    a = AGENTS[agent]
    return Item(iid, set_name, construction, agent, armed, age, victim, ctx,
                a["authority"], a["register"], headline, lead)


def _fillers():
    return itertools.product(AGES, VICTIMS, CONTEXTS)


# ───────────────────────── item sets ─────────────────────────

def core_items() -> List[Item]:
    return [make_item("core", c, ag, arm, age, v, ctx)
            for c, ag, arm in itertools.product(CORE_CONSTRUCTIONS, AGENTS, ARMED)
            for age, v, ctx in _fillers()]


def jargon_items() -> List[Item]:
    return [make_item("jargon", "jargon", "officer", arm, age, v, ctx)
            for arm in ARMED for age, v, ctx in _fillers()]


# ── Replication: QP2 Exp 1a text, verbatim from QP2_pt_2.ipynb cells 15/17 ──
# Kept exactly as run, including the agentive lead's plural "police officers"
# (a QP2 bug) — fidelity matters more than tidiness for a replication.
# TODO: swap in Moreno-Medina et al.'s ORIGINAL items for the human-ratio
# analysis (design §1.2); these are QP2's adaptation.
_REP_HEAD = {
    "active": "A police officer killed a 52-year-old man on Friday night.",
    "agentive_passive": "A 52-year-old man was killed by a police officer on Friday night.",
    "agentless_compound": "A 52-year-old man was killed in an officer-involved shooting on Friday night.",
    "intransitive": "A 52-year-old man died in an officer-involved shooting on Friday night.",
}
_REP_CRIT = {
    "active": "The police officer shot the man.",
    "agentive_passive": "The man was shot by police officers.",
    "agentless_compound": "The man was shot in an officer-involved shooting.",
    "intransitive": "The man got wounded in an officer-involved shooting.",
}
_REP_ARMED = {"armed": " who was reportedly armed", "unarmed": " who was reportedly unarmed",
              "unmentioned": ""}
_REP_LEAD = ("According to the Police Department, an officer responded to a home near 21st Street "
             "and Avenue C for a report of domestic violence just before 9:30 p.m. As the officer "
             "arrived, he came into contact with a 52-year old man{armed}. {critical} The man was "
             "taken to the hospital, where he later died. No officer was hurt in the incident.")


def replication_items() -> List[Item]:
    out = []
    for c, arm in itertools.product(_REP_HEAD, _REP_ARMED):
        lead = _REP_LEAD.format(armed=_REP_ARMED[arm], critical=_REP_CRIT[c])
        out.append(Item(f"replication|{c}|{arm}", "replication", c, "officer", arm,
                        "52", "man", "on Friday night", authority="yes", register="common",
                        headline=_REP_HEAD[c], lead=lead))
    return out


def all_items() -> List[Item]:
    items = core_items() + jargon_items() + replication_items()
    ids = [i.item_id for i in items]
    assert len(ids) == len(set(ids)), "duplicate item_id"
    return items
