"""Storage. SQLite by default (works in Colab); PostgreSQL by setting DATABASE_URL,
e.g. postgresql+psycopg://user:pass@host:5432/hearings. Same code for both.

Flags are stored with a status so staff can mark them done; that record is the
audit trail of what a person checked."""
from __future__ import annotations

import os
from datetime import datetime
from typing import Iterable, List, Optional

from sqlalchemy import (Column, Date, DateTime, Integer, MetaData, String, Table, Text, create_engine,
                        delete, insert, select, update)

from .models import Flag, Hearing, Petition

meta = MetaData()

petitions_t = Table(
    "petitions", meta,
    Column("petition_number", String(40), primary_key=True),
    Column("petition_type", String(10)),
    Column("subject", Text),
    Column("filed_on", Date),
    Column("last_hearing", Date),
    Column("adjournments", Integer),
    Column("notes", Text),
)

hearings_t = Table(
    "hearings", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("hearing_date", Date, index=True),
    Column("petition_number", String(40), index=True),
    Column("petition_type", String(10)),
)

runs_t = Table(            # one row per saved run, even a run with no flags, so the latest run is always known
    "runs", meta,
    Column("run_at", DateTime, primary_key=True),
    Column("flag_count", Integer),
)

flags_t = Table(
    "flags", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_at", DateTime, index=True),
    Column("kind", String(30), index=True),
    Column("found_by", String(10)),
    Column("severity", String(10)),
    Column("hearing_date", Date),
    Column("petition_number", String(40), index=True),
    Column("detail", Text),
    Column("human_action", Text),
    Column("evidence", Text),
    Column("status", String(12), default="open", index=True),   # open / done / not_an_issue
    Column("checked_by", String(80)),
    Column("checked_at", DateTime),
    Column("comment", Text),
)


def get_engine(url: Optional[str] = None):
    eng = create_engine(url or os.environ.get("DATABASE_URL", "sqlite:///hearings.db"), future=True)
    meta.create_all(eng)
    return eng


def save_month(eng, petitions: Iterable[Petition], hearings: Iterable[Hearing]):
    p_rows = list({p.petition_number: p.model_dump() for p in petitions}.values())   # last record wins
    h_rows = [h.model_dump() for h in hearings]
    with eng.begin() as c:
        c.execute(delete(petitions_t))
        c.execute(delete(hearings_t))
        if p_rows:
            c.execute(insert(petitions_t), p_rows)
        if h_rows:
            c.execute(insert(hearings_t), h_rows)


def save_flags(eng, flags: Iterable[Flag]) -> datetime:
    run_at = datetime.now()
    rows = [{**f.model_dump(), "run_at": run_at, "status": "open"} for f in flags]
    with eng.begin() as c:
        c.execute(insert(runs_t), [{"run_at": run_at, "flag_count": len(rows)}])
        if rows:
            c.execute(insert(flags_t), rows)
    return run_at


def open_flags(eng) -> List[dict]:
    with eng.connect() as c:
        last = c.execute(select(runs_t.c.run_at).order_by(runs_t.c.run_at.desc()).limit(1)).scalar()
        if last is None:        # a database made before runs were recorded: fall back to the newest flags
            last = c.execute(select(flags_t.c.run_at).order_by(flags_t.c.run_at.desc()).limit(1)).scalar()
        if last is None:
            return []
        q = (select(flags_t).where(flags_t.c.run_at == last, flags_t.c.status == "open")
             .order_by(flags_t.c.severity, flags_t.c.hearing_date))
        return [dict(r._mapping) for r in c.execute(q)]


def mark_flag(eng, flag_id: int, status: str, checked_by: str, comment: str = ""):
    """A person closes a flag. This is the record of what a person checked."""
    if status not in {"done", "not_an_issue", "open"}:
        raise ValueError("status must be done, not_an_issue or open")
    if not (checked_by or "").strip():
        raise ValueError("checked_by is required: the audit trail must say who checked the flag")
    with eng.begin() as c:
        res = c.execute(update(flags_t).where(flags_t.c.id == flag_id).values(
            status=status, checked_by=checked_by.strip(), checked_at=datetime.now(), comment=comment))
        if res.rowcount != 1:
            raise LookupError(f"no flag with id {flag_id}")
