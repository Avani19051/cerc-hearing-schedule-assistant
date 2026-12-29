"""Shared strategies and fakes for the fuzz tests. No network, no API key."""
import json
from datetime import date, timedelta
from types import SimpleNamespace as NS

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

FUZZ = settings(max_examples=200, deadline=None, suppress_health_check=list(HealthCheck))
FUZZ_SMALL = settings(max_examples=60, deadline=None, suppress_health_check=list(HealthCheck))

TYPES = ["MP", "TP", "RP", "IA", "TT"]


def ccmas_date(d: date) -> str:
    return d.strftime("%a %b %d 00:00:00 IST %Y")


pnums = st.builds(lambda n, t, y: f"{n}/{t}/{y}", st.integers(1, 9999), st.sampled_from(TYPES), st.integers(2000, 2030))
dates_2027 = st.dates(min_value=date(2027, 1, 1), max_value=date(2027, 12, 31))

# junk that must never become a date; no digits, so it can't look like an ISO date either
junk_dates = st.one_of(st.just(""), st.text(alphabet=st.characters(blacklist_categories=("Nd", "Cs")), max_size=40),
                       st.sampled_from(["Mon Feb 30 00:00:00 IST 2027", "Sat Feb 29 00:00:00 IST 2025",
                                        "Mon Jan 04 25:00:00 IST 2027", "Mon Jan 04", "tomorrow"]))

WORDS = ("tariff transmission solar wind hydro thermal compensation change law GST discom surcharge review "
         "truing deviation settlement Khavda Bhadla Rewa Sipat connectivity reserve ancillary").split()
subjects = st.lists(st.sampled_from(WORDS), min_size=1, max_size=6).map(" ".join)

NOTE_BITS = ["Heard.", "Adjourned.", "List after 2 weeks.", "List after four weeks.", "Order reserved.",
             "Matter disposed of.", "List not before 20.01.2027.", "Urgent listing sought.", "Tag with connected matters.",
             "Respondent seeks time to file reply.", "Settlement talks on.", "List for final hearing.", "", "सुनवाई स्थगित।",
             "🙂", "‏قائمة‏", "List after 52 weeks."]
notes = st.lists(st.sampled_from(NOTE_BITS), max_size=4).map(" ".join)


def fake_parse_client(reply):
    """OpenAI client whose .chat.completions.parse returns `reply` as message.parsed."""
    return NS(chat=NS(completions=NS(parse=lambda **kw: NS(choices=[NS(message=NS(parsed=reply))]))))


def tool_call(name, args, id="c1"):
    return NS(id=id, function=NS(name=name, arguments=args))


def fake_agent_client(script):
    """Each create() returns the next item: a list of tool calls, or a final text answer."""
    it = iter(script)

    def create(**kw):
        x = next(it)
        if isinstance(x, str):
            return NS(choices=[NS(message=NS(content=x, tool_calls=None))])
        return NS(choices=[NS(message=NS(content="", tool_calls=x))])

    return NS(chat=NS(completions=NS(create=create)))


def final(answer, nums=(), days=()):
    return json.dumps({"answer": answer, "petition_numbers": list(nums), "dates": [str(d) for d in days]})
