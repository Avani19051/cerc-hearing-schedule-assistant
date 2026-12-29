"""Ask the schedule in plain English.

The agent cannot see the data directly. It can only call the fixed query
functions below, and every date or petition number in its answer is checked
against what those tools returned. Anything it did not get from a tool is
removed and the answer is marked as needing a person. So it can explain the
schedule, but it cannot invent or change a date.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field, ValidationError

from .models import Flag, Hearing, Petition

PNUM = re.compile(r"\b\d{1,4}/[A-Z]{2,7}/\d{4}\b")


class Answer(BaseModel):
    answer: str = Field(description="Plain-words answer, 1-3 sentences")
    petition_numbers: List[str] = []
    dates: List[date] = []
    grounded: bool = True            # set by the checker, not trusted from the model
    tools_used: List[str] = []


class ScheduleData:
    """Read-only view of the month. These methods are the only tools the agent gets."""

    def __init__(self, hearings: Sequence[Hearing], petitions: Dict[str, Petition], flags: Sequence[Flag],
                 finder=None, order_index=None):
        self.hearings, self.petitions, self.flags, self.finder = list(hearings), petitions, list(flags), finder
        self.order_index = order_index

    def find_petition(self, petition_number: str) -> dict:
        p = self.petitions.get(petition_number)
        dates = sorted({h.hearing_date for h in self.hearings if h.petition_number == petition_number})
        return {"petition_number": petition_number, "found": bool(p or dates),
                "type": p.petition_type if p else None, "subject": p.subject if p else None,
                "last_hearing": p.last_hearing if p else None, "adjournments": p.adjournments if p else None,
                "listed_on": dates}

    def hearings_on(self, day: str) -> dict:
        d = datetime.strptime(day, "%Y-%m-%d").date()
        nums = sorted({h.petition_number for h in self.hearings if h.hearing_date == d})
        return {"day": d, "count": len(nums),
                "matters": [{"petition_number": n, "subject": self.petitions[n].subject if n in self.petitions else None}
                            for n in nums]}

    def count_hearings(self, petition_type: Optional[str] = None, from_day: Optional[str] = None,
                       to_day: Optional[str] = None) -> dict:
        lo = datetime.strptime(from_day, "%Y-%m-%d").date() if from_day else date.min
        hi = datetime.strptime(to_day, "%Y-%m-%d").date() if to_day else date.max
        hs = [h for h in self.hearings if lo <= h.hearing_date <= hi
              and (petition_type is None or h.petition_type == petition_type.upper())]
        uniq = {(h.hearing_date, h.petition_number) for h in hs}
        return {"count": len(uniq), "petition_type": petition_type, "from": from_day, "to": to_day,
                "by_day": {str(k): v for k, v in sorted(Counter(d for d, _ in uniq).items())}}

    def search_subject(self, query: str, k: int = 5) -> dict:
        if self.finder is None:
            q = query.lower()
            hits = [(n, 1.0) for n, p in self.petitions.items() if any(w in p.subject.lower() for w in q.split())]
        else:
            hits = self.finder.search(query, k)
        out = []
        for n, score in hits[:k]:
            info = self.find_petition(n)
            out.append({"petition_number": n, "score": round(score, 2), "subject": info["subject"],
                        "listed_on": info["listed_on"]})
        return {"query": query, "results": out}

    def open_flags(self, petition_number: Optional[str] = None) -> dict:
        fs = [f for f in self.flags if petition_number is None or f.petition_number == petition_number]
        return {"flags": [{"petition_number": f.petition_number, "date": f.hearing_date, "detail": f.detail,
                           "what_to_do": f.human_action} for f in fs]}

    def search_orders(self, query: str, petition_number: Optional[str] = None) -> dict:
        """RAG retrieval as a tool: the agent can read order paragraphs, with their ids."""
        if self.order_index is None:
            return {"results": []}
        hits = self.order_index.search(query, petition_number)
        return {"results": [{"chunk_id": c.chunk_id, "source": c.cite(), "text": c.text, "score": round(s, 2)}
                            for c, s in hits]}

    def tool_map(self):
        return {"find_petition": self.find_petition, "hearings_on": self.hearings_on,
                "count_hearings": self.count_hearings, "search_subject": self.search_subject,
                "open_flags": self.open_flags, "search_orders": self.search_orders}


TOOLS = [
    {"type": "function", "function": {"name": "find_petition",
        "description": "Type, subject, last hearing, adjournments and the dates a petition is listed on.",
        "parameters": {"type": "object", "properties": {"petition_number": {"type": "string",
                       "description": "e.g. 101/TP/2026"}}, "required": ["petition_number"]}}},
    {"type": "function", "function": {"name": "hearings_on", "description": "Matters listed on one day.",
        "parameters": {"type": "object", "properties": {"day": {"type": "string", "description": "YYYY-MM-DD"}},
                       "required": ["day"]}}},
    {"type": "function", "function": {"name": "count_hearings",
        "description": "Count listed matters, optionally by petition type (MP, TP, RP, IA, TT) and date range.",
        "parameters": {"type": "object", "properties": {
            "petition_type": {"type": "string"}, "from_day": {"type": "string", "description": "YYYY-MM-DD"},
            "to_day": {"type": "string", "description": "YYYY-MM-DD"}}}}},
    {"type": "function", "function": {"name": "search_subject",
        "description": "Find petitions by what they are about, e.g. 'GST solar change in law'.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "search_orders",
        "description": "Search the order sheets (records of proceedings). Returns paragraphs with petition, order date "
                       "and paragraph number. Use for what an order said or directed; quote the source in the answer.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                       "petition_number": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "open_flags",
        "description": "Open flags and what a person should do, optionally for one petition.",
        "parameters": {"type": "object", "properties": {"petition_number": {"type": "string"}}}}},
]

AGENT_PROMPT = """You answer questions from CERC registry staff about the hearing schedule.
Today is {today}. Hearing dates are fixed by the Commission: never suggest, change or predict a date.
Always call tools to get facts; do not answer from memory. If the tools do not have the answer, say so.
Reply with ONLY a JSON object: {{"answer": str, "petition_numbers": [str], "dates": ["YYYY-MM-DD"]}}
List in petition_numbers and dates every petition number and date your answer mentions."""


def _collect(obj, nums: set, dates: set):
    """Every petition number and date that appeared in tool results."""
    if isinstance(obj, dict):
        for v in obj.values():
            _collect(v, nums, dates)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, nums, dates)
    elif isinstance(obj, date):
        dates.add(obj)
    elif isinstance(obj, str):
        nums.update(PNUM.findall(obj))
        try:
            dates.add(datetime.strptime(obj, "%Y-%m-%d").date())
        except ValueError:
            pass


def ground(ans: Answer, seen_nums: set, seen_dates: set) -> Answer:
    """Drop anything the tools did not return. If something had to be dropped, say so."""
    bad_n = [n for n in ans.petition_numbers if n not in seen_nums]
    bad_d = [d for d in ans.dates if d not in seen_dates]
    for n in PNUM.findall(ans.answer):
        if n not in seen_nums and n not in bad_n:
            bad_n.append(n)
    if bad_n or bad_d:
        ans.grounded = False
        ans.petition_numbers = [n for n in ans.petition_numbers if n in seen_nums]
        ans.dates = [d for d in ans.dates if d in seen_dates]
        ans.answer += (" [Check needed: the answer mentioned "
                       + ", ".join([*bad_n, *(str(d) for d in bad_d)]) + ", which the schedule data did not return.]")
    return ans


class ScheduleAgent:
    """LLM + tool use. Each question: the model calls tools, then answers; the answer is grounded."""
    name = "openai-agent"

    def __init__(self, data: ScheduleData, client=None, model: Optional[str] = None, max_steps: int = 6,
                 today: Optional[date] = None):
        if client is None:
            from .llm import make_client
            client = make_client()
        from .llm import DEFAULT_MODEL
        self.data, self.client, self.model = data, client, model or DEFAULT_MODEL
        self.max_steps, self.today = max_steps, today or date.today()
        self.trace: List[str] = []

    def ask(self, question: str) -> Answer:
        try:
            if getattr(self, "_dead", None):     # failed once already: go straight to the fallback
                raise self._dead
            return self._ask(question)
        except Exception as e:              # API down, no credits, bad key: keep answering from the data
            self._dead = e
            a = OfflineQA(self.data, year=self.today.year).ask(question)
            a.tools_used = a.tools_used + [f"(LLM failed: {type(e).__name__}; offline answer)"]
            return a

    def _ask(self, question: str) -> Answer:
        tools = self.data.tool_map()
        seen_n, seen_d, used = set(), set(), []
        msgs = [{"role": "system", "content": AGENT_PROMPT.format(today=f"{self.today:%Y-%m-%d}")},
                {"role": "user", "content": question}]
        for _ in range(self.max_steps):
            res = self.client.chat.completions.create(model=self.model, messages=msgs, tools=TOOLS, temperature=0)
            msg = res.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                ans = self._parse(msg.content or "")
                ans.tools_used = used
                return ground(ans, seen_n, seen_d)
            msgs.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": c.id, "type": "function",
                                         "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                        for c in calls]})
            for c in calls:
                fn = tools.get(c.function.name)
                try:
                    result = fn(**json.loads(c.function.arguments or "{}")) if fn else {"error": "unknown tool"}
                except Exception as e:      # bad arguments go back to the model instead of crashing
                    result = {"error": f"{type(e).__name__}: {e}"}
                _collect(result, seen_n, seen_d)
                used.append(c.function.name)
                self.trace.append(f"{c.function.name}({c.function.arguments})")
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, default=str)})
        return Answer(answer="I could not finish looking this up; please check CCMAS directly.", grounded=False,
                      tools_used=used)

    @staticmethod
    def _parse(text: str) -> Answer:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return Answer.model_validate_json(m.group(0) if m else text)
        except (ValidationError, AttributeError):
            return Answer(answer=text.strip() or "No answer.", grounded=False)


MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], 1)}


class OfflineQA:
    """No-LLM fallback: understands a few fixed question shapes."""
    name = "offline-patterns"

    def __init__(self, data: ScheduleData, year: int = 2027):
        self.data, self.year = data, year

    def _day(self, q: str) -> Optional[date]:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", q)
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        m = re.search(r"\b(\d{1,2})\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*", q.lower())
        if m:
            return date(self.year, MONTHS[m[2]], int(m[1]))
        return None

    def ask(self, question: str) -> Answer:
        q = question.strip()
        nums = PNUM.findall(q.upper())
        if nums:
            info = self.data.find_petition(nums[0])
            if not info["found"]:
                return Answer(answer=f"{nums[0]} is not in this month's schedule.", tools_used=["find_petition"])
            when = ", ".join(f"{d:%a %d %b}" for d in info["listed_on"]) or "not listed this month"
            flags = self.data.open_flags(nums[0])["flags"]
            extra = f" {len(flags)} open flag(s): {flags[0]['detail']}" if flags else ""
            return Answer(answer=f"{nums[0]} ({info['type']}: {info['subject']}) is listed on {when}.{extra}",
                          petition_numbers=[nums[0]], dates=info["listed_on"],
                          tools_used=["find_petition", "open_flags"])
        d = self._day(q)
        if d and re.search(r"how many|count|number of", q.lower()) is None:
            r = self.data.hearings_on(d.isoformat())
            listed = ", ".join(m["petition_number"] for m in r["matters"]) or "nothing"
            return Answer(answer=f"{r['count']} matter(s) on {d:%a %d %b}: {listed}.",
                          petition_numbers=[m["petition_number"] for m in r["matters"]], dates=[d],
                          tools_used=["hearings_on"])
        m = re.search(r"\b(MP|TP|RP|IA|TT)\b", q.upper())
        if re.search(r"how many|count|number of", q.lower()):
            r = self.data.count_hearings(m[1] if m else None)
            what = f"{m[1]} " if m else ""
            return Answer(answer=f"{r['count']} {what}matter(s) are listed this month.", tools_used=["count_hearings"])
        if re.search(r"flag|problem|issue|check", q.lower()):
            fs = self.data.open_flags()["flags"]
            return Answer(answer=f"{len(fs)} open flag(s). First: {fs[0]['detail'] if fs else 'none'}",
                          tools_used=["open_flags"])
        r = self.data.search_subject(q)
        if not r["results"]:
            return Answer(answer="I couldn't match that to the schedule.", grounded=False)
        top = r["results"][0]
        when = ", ".join(f"{x:%d %b}" for x in top["listed_on"]) or "not listed this month"
        return Answer(answer=f"Closest match: {top['petition_number']} ({top['subject']}), listed on {when}.",
                      petition_numbers=[top["petition_number"]], dates=top["listed_on"], tools_used=["search_subject"])


def get_qa(data: ScheduleData, prefer_llm: bool = True, today: Optional[date] = None):
    import os
    if prefer_llm and os.environ.get("OPENAI_API_KEY"):
        try:
            return ScheduleAgent(data, today=today)
        except Exception as e:
            print(f"LLM unavailable ({e}); using offline Q&A")
    return OfflineQA(data, year=(today or date.today()).year)
