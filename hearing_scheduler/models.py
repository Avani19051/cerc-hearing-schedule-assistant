"""Data shapes shared by every part of the tool.

Hearing dates are fixed by the Commission. Nothing in this package proposes or
changes a date: the tool reads the schedule, checks it, explains it, and raises
flags. Every flag says what a person should do about it.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

PetitionType = Literal["MP", "TP", "RP", "IA", "TT", "UNKNOWN"]


class Petition(BaseModel):
    petition_number: str
    petition_type: PetitionType = "UNKNOWN"
    subject: str = ""
    filed_on: Optional[date] = None
    last_hearing: Optional[date] = None
    adjournments: int = 0
    notes: str = ""          # free-text order note from the last hearing


class Hearing(BaseModel):
    """One petition listed on one day, exactly as CCMAS reports it. Read-only."""
    hearing_date: date
    petition_number: str
    petition_type: PetitionType = "UNKNOWN"


class ParseIssue(BaseModel):
    """A CCMAS record we could not use. Kept, never silently dropped."""
    raw: str
    problem: str


class NoteExtraction(BaseModel):
    """Structured reading of a free-text order note (the LLM's output schema)."""
    action: Literal["adjourn", "list_for_hearing", "reserve_order", "dispose", "unknown"] = Field(
        description="What the note says should happen next")
    not_before: Optional[date] = Field(None, description="Earliest hearing date the order allows, if it gives one")
    after_weeks: Optional[int] = Field(None, description="'List after N weeks' -> N")
    requested_by: Literal["petitioner", "respondent", "commission", "unknown"] = "unknown"
    urgent: bool = False
    needs_human: bool = Field(
        False, description="True if the note is ambiguous, contradictory or needs a judgement call")
    evidence: str = Field("", description="The exact phrase from the note that supports this reading")


FlagKind = Literal["data_quality", "listing_vs_order", "connected_matters", "unclear_order", "heavy_day",
                   "repeated_adjournment"]


class Flag(BaseModel):
    kind: FlagKind
    found_by: Literal["rule", "ai"]          # which part of the tool raised it
    severity: Literal["check", "info"] = "check"
    hearing_date: Optional[date] = None
    petition_number: Optional[str] = None
    detail: str                               # what was found, in plain words
    human_action: str                         # what a person should do about it
    evidence: Optional[str] = None            # v3: the order paragraph the flag rests on (from RAG)


class DayBrief(BaseModel):
    """Plain-words summary of one day's list, for staff and bench preparation."""
    hearing_date: date
    total: int
    by_type: Dict[str, int]
    summary: str = Field(description="3-5 sentences: what is listed, themes, anything to watch")
    watch_items: List[str] = Field(default_factory=list, description="Short bullet items needing attention")
