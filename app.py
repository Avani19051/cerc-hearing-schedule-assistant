"""Hearing Schedule v3 (with RAG) - Streamlit app for CERC registry staff.

Dates are shown exactly as CCMAS has them. The app never changes a date:
it checks the schedule, explains it, and lists what a person should look at.

Run:  streamlit run app.py
Env:  CCMAS_URL      e.g. http://<ccmas-host>:8080/ccmas/rest/tentativeHearingSearch  (unset = sample data)
      OPENAI_API_KEY optional; without it the rule-based fallbacks run
      DATABASE_URL   optional; default sqlite:///hearings.db
"""
from datetime import date

import pandas as pd
import streamlit as st

from hearing_scheduler import db
from hearing_scheduler.evals import eval_cross_check, eval_note_reading, eval_qa, eval_rag
from hearing_scheduler.llm import RegexExtractor, get_extractor
from hearing_scheduler.pipeline import run

st.set_page_config(page_title="Hearing Schedule v3", layout="wide")
st.title("Hearing Schedule")
st.caption("Dates are read from CCMAS and never changed here. Flags tell staff what to check.")

import os
import calendar as _cal

FIRST_YEAR = 2015                       # earliest year offered; CCMAS-era listings
LAST_YEAR = date.today().year + 1
RANGES = {"1 month": 1, "3 months": 3, "6 months": 6, "1 year": 12, "2 years": 24}
from hearing_scheduler.llm import is_local_model
# most AI calls per load: no time-outs, no quota burn. A local model takes seconds per call, so fewer.
AI_BUDGET = int(os.environ.get("AI_BUDGET", "20" if is_local_model() else "40"))

c1, c2, c3, c4, c5 = st.columns([1.1, 1, 1, 1.1, 1.4])
hearing_type = c1.selectbox("Hearing type", ["Tentative", "Advance"])
month = c2.selectbox("From month", list(range(1, 13)), index=0, format_func=lambda m: _cal.month_name[m])
years = list(range(LAST_YEAR, FIRST_YEAR - 1, -1))
year = c3.selectbox("From year", years, index=years.index(2027) if 2027 in years else 0)
span = RANGES[c4.selectbox("Show", list(RANGES), index=0,
                           help="How many months to load. Longer ranges make one CCMAS call per month.")]
use_llm = c5.toggle("Use AI (needs OPENAI_API_KEY)", value=bool(os.environ.get("OPENAI_API_KEY")),
                    help=f"At most {AI_BUDGET} AI calls per load (set AI_BUDGET to change); the rest use the "
                         "rule versions, so long ranges never time out.")
end_y, end_m = divmod((year * 12 + month - 1) + span - 1, 12)
end_m += 1
st.caption(f"Showing {_cal.month_abbr[month]} {year} – {_cal.month_abbr[end_m]} {end_y}")


@st.cache_resource(show_spinner="Reading the schedule…", max_entries=12)
def load(hearing_type, month, year, span, use_llm):
    url = os.environ.get("CCMAS_URL")
    return run(ccmas_url=url, hearing_type=hearing_type, month=month, year=year, months=span,
               prefer_llm=use_llm, ai_budget=AI_BUDGET)


try:
    res = load(hearing_type, month, year, span, use_llm)
except Exception as e:                       # e.g. CCMAS unreachable: say so instead of a stack trace
    st.error(f"Could not read the schedule: {e}")
    st.stop()
if not os.environ.get("CCMAS_URL"):
    st.info("Showing synthetic sample data (CCMAS_URL not set). Nothing here is real CERC data.")

checks = [f for f in res.flags if f.severity == "check"]
# once a run's flags are saved, the counts come from the review list, so they drop as staff close flags
eng = db.get_engine()
saved = db.open_flags(eng)
open_checks = sum(1 for f in saved if f["severity"] == "check") if saved else len(checks)
open_info = sum(1 for f in saved if f["severity"] == "info") if saved else len(res.flags) - len(checks)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matters listed", len({(h.hearing_date, h.petition_number) for h in res.hearings}),
          help="Each petition counted once per day")
m2.metric("Days with hearings", len({h.hearing_date for h in res.hearings}))
m3.metric("Need a person", open_checks, help="Open flags; closes as staff mark them done")
m4.metric("For information", open_info)
st.caption("Engines: " + ", ".join(f"{k} = {v}" for k, v in res.used.items() if k != "ai_error"))
if any("LLM failed" in v for v in res.used.values()):
    st.warning("The AI service did not answer (for example: no API credits, wrong key or no internet), so the "
               "rule-based versions were used for those steps. Everything still works; turn AI off to hide this."
               + (f"\n\n**What the AI service said:** {res.used['ai_error']}  \n"
                  f"Model: `{os.environ.get('OPENAI_MODEL', 'default')}`" if res.used.get("ai_error") else ""))

tab_cal, tab_flags, tab_brief, tab_ask, tab_rag, tab_eval = st.tabs(
    ["Calendar", f"For staff to check ({open_checks})", "Day brief", "Ask the schedule", "Ask the order sheets",
     "Evals"])

with tab_cal:
    try:
        from streamlit_calendar import calendar
        # same format as the internship version: one bar per day, "Total: 2 | MP(2): 102/MP/2026, 103/MP/2026"
        # plus: red when a person must check something that day, and click a day to see its matters
        def flags_for(num, d):
            return [f for f in checks if f.petition_number == num and f.hearing_date in (d, None)]
        by_day = {}
        for h in res.hearings:
            by_day.setdefault(h.hearing_date, {}).setdefault(h.petition_number, h.petition_type)
        events = []
        for d in sorted(by_day):
            nums = by_day[d]
            by_type = {}
            for n, t in sorted(nums.items()):
                by_type.setdefault(t, []).append(n)
            title = f"Total: {len(nums)} | " + " | ".join(f"{t}({len(v)}): {', '.join(v)}"
                                                         for t, v in sorted(by_type.items()))
            matters = []
            for n, t in sorted(nums.items()):
                p = res.petitions.get(n)
                matters.append({"petition": n, "type": t, "subject": p.subject if p and p.subject else "(no record)",
                                "flags": [{"detail": f.detail, "todo": f.human_action} for f in flags_for(n, d)]})
            flagged = any(m["flags"] for m in matters)
            events.append({"title": ("⚠ " if flagged else "") + title, "start": d.isoformat(), "allDay": True,
                           "color": "#A32D2D" if flagged else "#185FA5",
                           "extendedProps": {"date": d.isoformat(), "matters": matters}})
        st.caption("Each bar: total matters that day, by petition type. Red ⚠ = a person must check something "
                   "before the hearing. Click a day's bar for details. Dates come from CCMAS and are never changed here.")
        end_excl = date(end_y + (end_m == 12), end_m % 12 + 1, 1)
        picked = calendar(events=events, options={
            "initialView": "dayGridMonth" if span == 1 else "multiMonthYear",
            "initialDate": f"{year}-{month:02d}-01", "editable": False, "eventDisplay": "block",
            "validRange": {"start": f"{year}-{month:02d}-01", "end": end_excl.isoformat()},
            "headerToolbar": {"left": "prev,next", "center": "title",
                              "right": "dayGridMonth,multiMonthYear,listMonth"},
            "buttonText": {"dayGridMonth": "Month", "multiMonthYear": "All months", "listMonth": "List"},
            "multiMonthMaxColumns": 3, "multiMonthMinWidth": 260, "dayMaxEvents": 2,
            "height": "auto", "titleFormat": {"year": "numeric", "month": "long"}},
            custom_css=".fc-event-title{white-space:normal;font-size:0.72rem;line-height:1.15}"
                      ".fc .fc-toolbar{flex-wrap:wrap;gap:6px}.fc .fc-toolbar-title{font-size:1.25rem}",
            key=f"cal-{year}-{month}-{span}")   # new key per range: the view resets instead of keeping the old one
        ev = (picked or {}).get("eventClick", {}).get("event") if isinstance(picked, dict) else None
        if ev:
            x = ev.get("extendedProps", {})
            st.subheader(f"Listed on {x.get('date')} (from CCMAS)")
            for m in x.get("matters", []):
                st.markdown(f"**{m['petition']}** ({m['type']}): {m['subject']}")
                for f in m["flags"]:
                    st.error(f"{f['detail']}  \n**What to do:** {f['todo']}")
    except ImportError:
        st.warning("pip install streamlit-calendar for the calendar view")
    st.dataframe(pd.DataFrame([{"date": h.hearing_date, "petition": h.petition_number, "type": h.petition_type,
                                "subject": res.petitions.get(h.petition_number).subject
                                if h.petition_number in res.petitions else ""} for h in res.hearings]),
                 width="stretch", hide_index=True)

with tab_flags:
    st.write("Each item says what was found and **what a person should do**. Mark it once it is checked.")
    if st.button("Save this run's flags to the review list"):
        db.save_month(eng, res.petitions.values(), res.hearings)
        db.save_flags(eng, res.flags)
        st.success("Saved.")
    stored = db.open_flags(eng)
    if stored:
        for f in stored:
            with st.expander(f"[{f['severity']}] {f['petition_number'] or ''} {f['hearing_date'] or ''} - {f['kind']}"):
                st.write(f["detail"])
                st.markdown(f"**What to do:** {f['human_action']}")
                if f.get("evidence"):
                    st.markdown(f"**Order says:** {f['evidence']}")
                st.caption(f"Raised by: {f['found_by']}")
                who = st.text_input("Checked by", key=f"who{f['id']}")
                note = st.text_input("Comment", key=f"note{f['id']}")
                a, b = st.columns(2)
                if a.button("Done", key=f"done{f['id']}") and who:
                    db.mark_flag(eng, f["id"], "done", who, note); st.rerun()
                if b.button("Not an issue", key=f"na{f['id']}") and who:
                    db.mark_flag(eng, f["id"], "not_an_issue", who, note); st.rerun()
    else:
        st.dataframe(pd.DataFrame([{"severity": f.severity, "date": f.hearing_date, "petition": f.petition_number,
                                    "found": f.detail, "what a person should do": f.human_action,
                                    "order says": f.evidence or "", "raised by": f.found_by} for f in res.flags]),
                     width="stretch", hide_index=True)

with tab_brief:
    days = sorted(res.briefs)
    if days:
        d = st.selectbox("Day", days, format_func=lambda x: x.strftime("%a %d %b %Y"))
        b = res.briefs[d]
        st.subheader(f"{b.hearing_date:%A %d %B}: {b.total} matter(s)")
        st.write(b.summary)
        for w in b.watch_items:
            st.markdown(f"- {w}")

with tab_ask:
    st.write("Ask about the schedule in plain English. Answers come only from the schedule data.")
    q = st.text_input("Question", placeholder="When is 106/TT/2026 listed?")
    if q:
        a = res.qa.ask(q)
        st.write(a.answer)
        st.caption(f"Tools used: {', '.join(a.tools_used) or '-'} · "
                   + ("checked against the data" if a.grounded else "NOT fully supported by the data - check CCMAS"))

with tab_rag:
    st.write("Ask what an order said. Answers quote the order paragraph, and every quote is checked against it.")
    rq = st.text_input("Question about the orders", placeholder="What did the last order in 106/TT/2026 direct?")
    if rq:
        a = res.rag.ask(rq)
        st.write(a.answer)
        for c, src in zip(a.citations, a.sources):
            st.markdown(f"> {c.quote}  \n— *{src}*")
        st.caption(("Quotes checked against the order sheets" if a.verified else
                    "NOT fully supported by the order sheets - check the file") + f" · engine: {a.engine}")
        with st.expander("Paragraphs retrieved"):
            for c, s in res.index.search(rq):
                st.markdown(f"`{s:.2f}` **{c.cite()}**: {c.text}")

with tab_eval:
    st.write("How well each AI step works, compared with plain rules.")
    rows = [eval_note_reading(RegexExtractor())]
    if use_llm and st.button("Run the LLM note-reading eval (18 API calls)"):
        rows.append(eval_note_reading(get_extractor(True)))
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k not in ("misses", "by_field")} for r in rows]),
                 hide_index=True)
    st.json(eval_cross_check(res))
    qa = eval_qa(res.qa)
    st.write(f"Ask the schedule ({qa['engine']}): {qa['passed']} passed, {qa['ungrounded_answers']} ungrounded")
    st.dataframe(pd.DataFrame(qa["rows"]), hide_index=True)
    rg = eval_rag(res.rag, res.index)
    st.write(f"Ask the order sheets ({rg['engine']}, {rg['index']}): retrieval {rg['retrieval_hit@3']}, "
             f"answers {rg['answers_right']}, quotes checked {rg['answers_with_checked_quotes']}")
    st.dataframe(pd.DataFrame(rg["rows"]), hide_index=True)
