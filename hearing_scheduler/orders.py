"""Synthetic order sheets (records of proceedings) for the sample petitions.

Not real CERC orders. They follow the usual shape: numbered paragraphs, one
document per hearing. Each petition has an earlier order and its last order, so
retrieval has to pick the right one when staff ask about "the last order".
In real use, load the Commission's order PDFs instead (see load_order_texts).
"""
from __future__ import annotations

import re

from datetime import date, timedelta
from typing import List

from pydantic import BaseModel

from .sample_data import ROWS


class OrderSheet(BaseModel):
    doc_id: str
    petition_number: str
    order_date: date
    title: str
    paragraphs: List[str]


EARLIER_DIRECTIONS = [
    "The respondents were directed to file their reply within two weeks, with an advance copy to the petitioner.",
    "The petitioner was directed to file the details of capital cost, additional capitalisation and funding on affidavit.",
    "The Commission directed the petitioner to place on record the correspondence with the respondent.",
    "Notice was issued to the respondents. The petitioner was directed to serve a copy of the petition on them.",
]


def make_order_sheets(rows=None, base: int = 101, shift: timedelta = timedelta(0)) -> List[OrderSheet]:
    pyear = (date(2026, 3, 1) + shift).year
    sheets = []
    for i, (t, subject, note, _adj, _listed, last) in enumerate(rows or ROWS):
        num = f"{base + i}/{t or 'MP'}/{pyear}"
        earlier = last - timedelta(days=35 + 3 * i)
        short = subject[0].lower() + subject[1:]
        sheets.append(OrderSheet(
            doc_id=f"ROP-{num.replace('/', '-')}-{earlier:%Y%m%d}", petition_number=num, order_date=earlier,
            title=f"Record of Proceedings, Petition No. {num}, hearing dated {earlier:%d.%m.%Y}",
            paragraphs=[
                "The matter was called out for hearing through video conferencing.",
                f"The petitioner has filed the present petition seeking {short}.",
                EARLIER_DIRECTIONS[i % len(EARLIER_DIRECTIONS)],
                "The matter shall be listed for hearing after completion of pleadings.",
            ]))
        sheets.append(OrderSheet(
            doc_id=f"ROP-{num.replace('/', '-')}-{last:%Y%m%d}", petition_number=num, order_date=last,
            title=f"Record of Proceedings, Petition No. {num}, hearing dated {last:%d.%m.%Y}",
            paragraphs=[
                "The matter was called out for virtual hearing.",
                f"Learned counsel for the petitioner made submissions on the {short}.",
                note or "No directions were recorded.",
                "This order was dictated in open court.",
            ]))
    return sheets


def load_order_texts(folder: str) -> List[OrderSheet]:
    """Real use: one .txt per order (e.g. extracted from the PDF), named
    <petition>_<YYYYMMDD>.txt with '/' in the petition number replaced by '-'.
    Paragraphs are split on blank lines."""
    import pathlib
    out = []
    for f in sorted(pathlib.Path(folder).glob("*.txt")):
        pet, ymd = f.stem.rsplit("_", 1)
        d = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:]))
        text = f.read_text(encoding="utf-8").replace("\r\n", "\n")
        paras = [p.strip() for p in re.split(r"\n[ \t]*\n", text) if p.strip()]   # a "blank" line may hold spaces
        num = pet.replace("-", "/")
        out.append(OrderSheet(doc_id=f.stem, petition_number=num, order_date=d,
                              title=f"Order in {num} dated {d:%d.%m.%Y}", paragraphs=paras))
    return out
