"""Parse templated Streaming VQA questions into structured queries.

Five of the six subcategories are generated from a small set of templates. Turning
each question into a structured query lets the system answer by looking at the right
moments of the video (or by querying an event log) instead of feeding a whole match
into a model.

Every function here reads only the question text, its options and its timestamp,
which are permitted inputs under the challenge rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .data import Question

# Canonical event types. Keys are regex fragments seen in the questions.
EVENTS = [
    (r"substituted (?:in|on)", "sub_on"),
    (r"substituted (?:out|off)", "sub_off"),
    (r"substitutions?", "substitution"),
    (r"injury treatment|injur(?:y|ies)", "injury"),
    (r"called offside|caught offside|offsides?", "offside"),
    (r"free kicks?", "free_kick"),
    (r"corners?", "corner"),
    (r"shots?", "shot"),
    (r"goals?", "goal"),
    (r"cards?", "card"),
]
_EVENT_RE = [(re.compile(p, re.I), e) for p, e in EVENTS]

# "First half, 03:22" / "first half, 03:22" / "approximately 03:22 in the first half"
_T1 = re.compile(r"(first|second) half,\s*(\d+):(\d{2})", re.I)
_T2 = re.compile(r"(\d+):(\d{2}) in the (first|second) half", re.I)


@dataclass
class GameTime:
    half: int          # 1 or 2
    seconds: int       # seconds since the half's kickoff as shown in the question

    def __str__(self) -> str:
        return f"H{self.half} {self.seconds // 60:02d}:{self.seconds % 60:02d}"


def parse_game_time(text: str) -> Optional[GameTime]:
    m = _T1.search(text)
    if m:
        return GameTime(1 if m.group(1).lower() == "first" else 2, int(m.group(2)) * 60 + int(m.group(3)))
    m = _T2.search(text)
    if m:
        return GameTime(1 if m.group(3).lower() == "first" else 2, int(m.group(1)) * 60 + int(m.group(2)))
    return None


def find_event(text: str) -> Optional[str]:
    for rx, ev in _EVENT_RE:
        if rx.search(text):
            return ev
    return None


@dataclass
class Query:
    kind: str                       # count | now_player | now_team | recall_player | recall_time | causal | unknown
    event: Optional[str] = None
    subject: Optional[str] = None   # player or team name the question is about
    window_min: Optional[int] = None  # counting window; None = whole match so far
    role: Optional[str] = None      # taken | had | involved | scored | made ...
    order: Optional[str] = None     # first | last (recall_time)
    ref_time: Optional[GameTime] = None  # recall_player: when the event happened
    option_times: Optional[list] = None  # recall_time: GameTime per option, same order as options


_COUNT = re.compile(
    r"^(?P<win>As of now|(?:In|Over) the whole match so far|(?:In|Over) the past (?P<n>\d+) minutes),\s*how many "
    r"(?:(?P<ev>.+?) (?:has|have) (?P<subj>.+?) (?P<role>taken|had|scored|made|been involved in)"
    r"|times has (?P<subj2>.+?) been caught offside)\?$",
    re.I,
)
_NOW_TEAM = re.compile(r"^Which team(?:'s player)? is (?P<rest>.+?)(?: now)?\?$", re.I)
_NOW_PLAYER = re.compile(r"^Who (?:is (?P<rest>.+?) now|was called offside)\?$", re.I)
_RECALL_PLAYER = re.compile(
    r"^Who (?:(?P<verb>took|scored|received|suffered) the (?P<ev>.+?) that occurred|was (?P<ev2>substituted (?:in|on|out|off)|called offside)) at (?P<t>.+)\?$",
    re.I,
)
_RECALL_TIME = re.compile(
    r"^Looking back, when (?:did|was) (?P<body>.+?)\?$", re.I)
_ORDER = re.compile(r"\b(first|last)\b", re.I)


def _subject_from_recall(body: str) -> Optional[str]:
    # body examples: "Cameron Borthwick-Jackson last take a corner",
    # "Chelsea take their first corner", "Manchester United's first awarded corner taken",
    # "Diego Costa first substituted off"
    m = re.match(r"^(?P<s>.+?)(?:'s)? (?:first|last|take|make|get|score|receive|suffer)\b", body)
    return m.group("s").strip() if m else None


def parse_question(q: Question) -> Query:
    text = q.text.strip()
    if q.subcategory == "causal reasoning":
        return Query(kind="causal", event=find_event(text), ref_time=None)

    m = _COUNT.match(text)
    if m:
        win = int(m.group("n")) if m.group("n") else None
        subj = m.group("subj") or m.group("subj2")
        ev = find_event(m.group("ev") or "offside")
        return Query(kind="count", event=ev, subject=subj, window_min=win, role=(m.group("role") or "had").lower())

    m = _RECALL_PLAYER.match(text)
    if m:
        return Query(kind="recall_player", event=find_event(m.group("ev") or m.group("ev2")),
                     ref_time=parse_game_time(m.group("t")))

    m = _RECALL_TIME.match(text)
    if m:
        body = m.group("body")
        order = _ORDER.search(body)
        return Query(
            kind="recall_time",
            event=find_event(body),
            subject=_subject_from_recall(body),
            order=order.group(1).lower() if order else None,
            option_times=[parse_game_time(o["text"]) for o in q.options],
        )

    m = _NOW_TEAM.match(text)
    if m:
        return Query(kind="now_team", event=find_event(m.group("rest")))

    m = _NOW_PLAYER.match(text)
    if m:
        return Query(kind="now_player", event=find_event(m.group("rest") or "offside"))

    return Query(kind="unknown", event=find_event(text))


EXPECTED_KIND = {
    "counting": "count",
    "recall_event_time": "recall_time",
    "recall_event_player": "recall_player",
    "event_team": "now_team",
    "event_player": "now_player",
    "causal reasoning": "causal",
}


def is_well_parsed(q: Question, p: Query) -> bool:
    """A parse is complete when it has the expected kind and every field that kind needs."""
    if p.kind != EXPECTED_KIND.get(q.subcategory):
        return False
    if p.kind == "causal":
        return True
    if p.event is None:
        return False
    if p.kind == "count":
        return bool(p.subject)
    if p.kind == "recall_player":
        return p.ref_time is not None
    if p.kind == "recall_time":
        return bool(p.subject) and p.order is not None and all(t is not None for t in p.option_times)
    return True
