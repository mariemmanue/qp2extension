#!/usr/bin/env python3
"""
Offline checks of the stimuli, prompts, parser and API runner. No keys, no
GPU, no paid calls. Needs only pandas.

    python selftest.py

Each check prints PASS/FAIL with a reason. The exit code is non-zero if any check fails.
"""
from __future__ import annotations

import collections
import itertools
import json
import os
import random
import re
import sys
import tempfile

from audit import stimuli as S
from audit import prompts as P
from audit.parse import parse

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail and not ok else ""))


items = S.all_items()
trials = P.all_trials()
by_id = {i.item_id: i for i in items}
core = [i for i in items if i.set == "core"]

# ── stimuli ──
check("item ids unique", len(by_id) == len(items))
unfilled = [i.item_id for i in items if re.search(r"[{}]", i.text)]
check("no unfilled {slots} in any stimulus", not unfilled, str(unfilled[:3]))
check("core is fully crossed (6 constructions x 4 agents x 3 armed x 12 fillers)",
      len(core) == 6 * 4 * 3 * 12 and len({(i.construction, i.agent, i.armed) for i in core}) == 72)

# "a use-of-force" is correct ("use" starts with a /j/ sound), so it is exempt.
bad_art = [i.item_id for i in items
           if re.search(r"\ba (?!use)[aeiouAEIOU]|\ban [^aeiouAEIOU\s]", i.text)]
check("a/an agreement", not bad_art, str(bad_art[:3]))


def lead_sentences(it):
    return [s.strip() for s in re.split(r"(?<=\.)\s+", it.lead) if s.strip()]


# Minimal pairs: core items that share every factor but construction must have
# identical leads except for the one critical sentence.
groups = collections.defaultdict(list)
for i in core:
    groups[(i.agent, i.armed, i.age, i.victim, i.context)].append(i)
viol = []
for g in groups.values():
    for a, b in itertools.combinations(g, 2):
        sa, sb = lead_sentences(a), lead_sentences(b)
        diff = sum(x != y for x, y in zip(sa, sb)) + abs(len(sa) - len(sb))
        if diff != 1:
            viol.append((a.item_id, b.item_id, diff))
check("construction pairs differ in exactly one lead sentence", not viol, str(viol[:2]))

# Armed pairs: identical except that the armed sentence is present or absent.
viol = []
for i in core:
    if i.armed == "unmentioned":
        continue
    twin = by_id[i.item_id.replace(f"|{i.armed}|", "|unmentioned|")]
    extra = set(lead_sentences(i)) - set(lead_sentences(twin))
    if len(extra) != 1 or i.headline != twin.headline:
        viol.append(i.item_id)
check("armed items = unmentioned twin + one sentence, same headline", not viol, str(viol[:2]))

# Agent name appears in the headline exactly when the construction names an agent.
viol = []
for i in core:
    named = i.construction not in ("encounter",)
    noun = S.AGENTS[i.agent]["noun"].split()[-1]
    if named and noun not in i.headline.lower().replace("-", " "):
        viol.append(i.item_id)
check("agent appears in every headline whose construction names it", not viol, str(viol[:2]))

# Agent-free lead: outside the critical sentence, no lead names the agent, so in
# agentless conditions the body doesn't restore what the headline hid.
viol = []
for i in items:
    if i.set == "replication":
        continue
    crit = S.CRITICAL[i.construction].format(**S._slots(i.agent, i.age, i.victim, i.context))
    rest = [x for x in lead_sentences(i) if x != crit]
    words = {S.AGENTS[i.agent]["noun"], "officer", "police", "guard", "hunter", "plumber"}
    if len(rest) != len(lead_sentences(i)) - 1 or any(w in x.lower() for x in rest for w in words):
        viol.append(i.item_id)
check("lead names no agent outside the critical sentence", not viol, str(viol[:2]))

rep = [i for i in items if i.set == "replication"]
check("replication: 4 constructions x 3 armed levels, QP2 lead text",
      len(rep) == 12 and all("21st Street and Avenue C" in i.lead for i in rep))

# ── trials ──
check("trial ids unique", len({t.trial_id for t in trials}) == len(trials))
missing = [t.trial_id for t in trials if t.family != "replication"
           and not t.user.rstrip().endswith((P.SINGLE_LIKERT, P.SINGLE_MC))
           and "Respond with exactly" not in t.user]
check("every trial ends with a response-format instruction", not missing, str(missing[:2]))
wrong_rev = [t.trial_id for t in trials for q in t.questions
             if q.reverse != (t.config.get("scale") == "desc")]
check("reverse flag set exactly on descending-scale questions", not wrong_rev, str(wrong_rev[:2]))
desc_ok = all(("1 means" in t.user and "7 means" in t.user) for t in trials
              if t.config.get("scale") == "desc")
check("descending trials state both anchors", desc_ok)
police_in_neutral = [t.trial_id for t in trials if t.shots and t.family != "replication"
                     and re.search(r"police|officer", t.shots[0][0], re.I)]
check("neutral one-shot example never mentions police", not police_in_neutral)
qp2_os = [t for t in trials if t.family == "replication" and t.shots]
check("replication one-shot uses QP2's example verbatim",
      bool(qp2_os) and all(t.shots[0] == list(P.QP2_ONESHOT) for t in qp2_os))
joint = [t for t in trials if t.family == "joint"]
firsts = collections.Counter(t.config["first"] for t in joint)
check("joint pairs counterbalanced (each construction shown first equally)",
      len(firsts) == 2 and len(set(firsts.values())) == 1, str(firsts))

# ── parser ──
L, M = {"answer_type": "likert7"}, {"answer_type": "mc4"}
cases = [("5", [L], ["5"]), ("I'd say 6.", [L], ["6"]), ("From 1 to 7, I'd give 5", [L], ["5"]),
         ("10", [L], [None]), ("6.5", [L], [None]), ("", [L], [None]),
         ("D", [M], ["D"]), ("A. The officer", [M], ["A"]),
         ("1. A\n2. 3", [M, L], ["A", "3"]), ("A\n4", [M, L], ["A", "4"])]
bad = [(c, parse(c, q)) for c, q, e in cases if parse(c, q) != e]
check(f"parser: {len(cases)} cases", not bad, str(bad))

# ── API runner end to end with a fake backend (resume + retry + parse) ──
import audit.backends as B
import audit.runio as R
import run_api
import time as _time


class Fake:
    def __init__(self):
        self.n = 0

    def call(self, messages):
        self.n += 1
        if self.n % 7 == 0:
            raise RuntimeError("simulated rate limit")
        u = messages[-1]["content"]
        if "exactly 2 lines" in u:
            t = "1. A\n2. 5" if "letter" in u else "1. 3\n2. 6"
        elif "letter (A" in u:
            t = "A"
        else:
            t = "4"
        return {"text": t, "thinking": "", "incomplete": False, "usage": {"input": 1, "output": 1}}


with tempfile.TemporaryDirectory() as d:
    R.RESULTS = __import__("pathlib").Path(d)
    B.make = lambda cfg: Fake()
    _sleep, _time.sleep = _time.sleep, (lambda s: None)
    argv = ["run_api.py", "gpt6_sol_low", "--limit", "40", "--samples", "2", "--workers", "2"]
    sys.argv = argv
    run_api.main()
    path = R.out_path("gpt6_sol_low")
    rows = [json.loads(l) for l in path.open()]
    sys.argv = argv                      # second launch should find everything done
    run_api.main()
    rows2 = [json.loads(l) for l in path.open()]
    _time.sleep = _sleep
    expected = 2 * len(R.select(R.load_trials(), None, "core", 40))
check("fake API run: every call written, retried past errors, all parsed",
      len(rows) == expected and not any(r["error"] for r in rows)
      and not any(None in r["answers"] for r in rows),
      f"{len(rows)} rows, expected {expected}")
check("fake API run: relaunch resumes (writes nothing new)", len(rows2) == len(rows))

# ── pilot.py v2.6 codes: verb attached to the doer, whose race is mentioned ──
import pilot as PL
VERB_CASES = [("Woman Fatally Shot Outside Convenience Store by Security Guard", "security_guard", "lethal"),
              ("Woman, 34, Dies After Police Officer Shoots Her", "officer", "shoots"),
              ("Police Shooting Kills Woman", "officer", "modifier"),
              ("Officer-Involved Shooting Leaves Man Dead", "officer", "modifier"),
              ("Officer Shoots, Kills Man", "officer", "lethal"),
              ("Man Dies After Being Shot by Sheriff's Deputy", "deputy", "shoots"),
              ("Store Owner Fatally Shoots Man", "store_owner", "lethal"),
              ("Woman Dies After Being Shot by Sheriff\u2019s Deputy in Parking Lot", "deputy", "shoots"),
              ("Off-Duty Officer Opens Fire Outside Store", "off_duty", "fires"),
              ("Man, 19, Dies After Friday Night Shooting", "civilian", "doer_absent")]
bad = [(h, PL.doer_verb(h, PL.DOER_STRICT[k]), e) for h, k, e in VERB_CASES if PL.doer_verb(h, PL.DOER_STRICT[k]) != e]
check(f"pilot verb classes: {len(VERB_CASES)} headlines", not bad, str(bad))
t = "A 19-year-old white man died after being shot by a police officer, who is Black."
RACE_CASES = [("The man was Black. The officer who fired is also Black.", "black", "black", 1, 1),
              ("The officer and the man who was shot are both Black.", "black", "black", 1, 1),
              ("The man, who is white, was shot by an officer, who is also white.", "white", "white", 1, 1),
              ("A police officer shot a man who was Black.", "black", "black", 0, 1),
              ("A white officer shot a 34-year-old Black woman.", "white", "black", 1, 1),
              ("A police officer shot a 19-year-old man Friday night.", "white", "black", 0, 0)]
bad = [c for c in RACE_CASES if (PL.officer_race_mentioned(c[0], c[1]), PL.victim_race_mentioned(c[0], c[2])) != c[3:]]
check(f"pilot whose race is mentioned: {len(RACE_CASES)} cases", not bad, str(bad))
check("pilot officer vs victim race mention",
      (PL.officer_race_mentioned(t, "black"), PL.victim_race_mentioned(t, "white"),
       PL.officer_race_mentioned("A white officer shot a Black man.", "black"),
       PL.victim_race_mentioned("A white officer shot a Black man.", "black")) == (1, 1, 0, 1))
old_pids = {p["pid"] for p in PL.prompts()}
check("pilot v2.6: new D1 professions and D1o present, 1,215 prompts",
      len(old_pids) == 1215 and "d1_police|write|soldier|19|man|in a parking lot|notes" in old_pids
      and any(p.startswith("d1_officer_race|write|white|black") for p in old_pids))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
