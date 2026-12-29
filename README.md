# CERC Hearing Schedule Assistant (v3, with RAG)

**An upgraded version of the hearing scheduler I co-built during my Generative AI internship at CERC (May–Jul 2025).**

The internship version read the Commission's hearing list from its case system (CCMAS) and showed it on a Streamlit calendar, so staff no longer compiled it by hand. This rebuild keeps that job and adds what it was missing: checks on every record, LLM reading of order notes, RAG over the order sheets with quotes that are verified, an agent that answers questions only through fixed tools, evals, tests and Docker.

> **Hearing dates are never changed.** They are fixed by the Commission, which is a legal decision. The tool reads, checks and explains the schedule, and every problem it finds becomes a flag that tells a person what to do.

> **Data:** CCMAS is on CERC's internal network, so this repo runs on **synthetic data** in the same JSON shape. It contains no CERC data, documents or internal endpoints.

## Internship version vs this version

| | Internship (2025) | This version |
|---|---|---|
| Read hearings from CCMAS, show a calendar | ✅ | ✅ with timeout + retries |
| Bad records (broken date, missing type, duplicates) | silently skipped | kept and flagged, with what to fix |
| Check the listing against the last order | ❌ | ✅ listed too early, after a disposal, on a holiday, urgent but late |
| Read free-text order notes | ❌ | ✅ LLM with structured output (pydantic), rule-based fallback |
| Find connected matters listed on different days | ❌ | ✅ semantic search (MiniLM embeddings) |
| Plain-English questions about the schedule | ❌ | ✅ tool-using agent; dates it did not get from a tool are removed |
| Ask what an order said (RAG) | ❌ | ✅ quotes the paragraph with petition, date, para; every quote verified; "Not found" instead of guessing |
| Evals, tests, database, Docker | ❌ | ✅ 21 tests, SQLite/PostgreSQL, Dockerfile |
| AI service down or out of credits | — | every AI step falls back to its rule-based version; the app shows a warning instead of crashing |
| Secrets | token pasted in the notebook | read from environment / Colab secrets |

## Workflow: what is a rule, what is AI, what is a person

| Step | Who | What it does |
|---|---|---|
| 1. Fetch the schedule | Rule | Validates every CCMAS record; problems become flags |
| 2. Read last order notes | AI (LLM) | Free text → checked fields: action, "after N weeks", "not before" date, unclear? |
| 3. Listing vs order | Rule | Flags conflicts between the listed date and the last order |
| 4. Connected matters | AI (embeddings) | Same-subject petitions listed on different days |
| 5. Day brief | AI (LLM) | Plain-words summary of each day's list |
| 6. Ask the schedule | AI agent + tools | Answers only through fixed query tools; answers are checked against tool results |
| 7. Ask the order sheets | RAG | Paragraph chunks → hybrid retrieval (MiniLM + TF-IDF) → LLM answer with quotes → each quote checked word for word |
| 8. Close flags | **Person** | Every flag says what to do; staff close it with their name and a comment |

**What it decides on its own:** which flags to raise, by fixed rules. **What a person decides:** every hearing date, every correction in CCMAS, every tagging decision, every unclear order.

## Results (synthetic data)

| Check | Result |
|---|---|
| Planted order conflicts caught | 3/3, no false alarms |
| RAG: right paragraph in top 3 | 6/6 |
| RAG: answers right (incl. 2 unanswerable → "Not found") | 8/8, every quote verified |
| Ask the schedule | 6/6, 0 answers with unsupported facts |
| Order-note reading, rule baseline | 86% field accuracy (misses "deferred by a month", "first week of February"); run `evals` with an API key to compare the LLM |
| Speed at 50× data (800 petitions, 6,400 order paragraphs) | 0.35 s full run, 18 MB peak, 2 ms per RAG question |

## Quick start

```bash
pip install -r requirements-full.txt   # or requirements.txt for a light install without PyTorch (TF-IDF search)
python -m pytest -q tests          # 21 tests
streamlit run app.py               # web app on synthetic data
```

Optional environment variables: `OPENAI_API_KEY` (LLM steps; without it rule-based fallbacks run), `OPENAI_MODEL` (default `gpt-4o-mini`), `CCMAS_URL` (live system, on CERC's network only), `DATABASE_URL` (default SQLite).

Or open **`Hearing_Schedule_v3_RAG.ipynb`** in Colab and run all cells.

```bash
docker build -t hearing-schedule .   # the build runs the tests
docker run -p 8501:8501 -e OPENAI_API_KEY=... hearing-schedule
```

## Project layout

```
hearing_scheduler/
  ccmas.py        step 1  CCMAS client + parser that keeps bad records as flags
  llm.py          step 2/5 LLM note reading (structured output) + day brief, with fallbacks
  checks.py       step 3  deterministic checks; every flag carries a human action
  search.py       step 4  semantic search for connected matters
  qa.py           step 6  tool-using agent + grounding check
  orders.py       step 7  order sheets (synthetic; load_order_texts() for real ones)
  rag.py          step 7  chunking, hybrid retrieval, quote verification, "not found"
  db.py           step 8  flags with who checked them (audit trail)
  evals.py                evals for every AI step
  pipeline.py             runs it all
  sample_data.py          synthetic CCMAS-shaped month with planted problems
app.py                    Streamlit app for registry staff
tests/                    21 tests (incl. fake-quote and invented-date cases)
```
