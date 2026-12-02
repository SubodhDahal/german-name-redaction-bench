"""Human review of the challenge sets: export a review sheet, apply it, measure agreement.

    piibench review export      write data/challenge/review/*.xlsx (never overwrites)
    piibench review apply       write reviewed fixes back to the challenge JSONL files
    piibench review agreement   compare the first and second reviewer on shared texts

The sheet shows each text in its [[name]] markup, so the reviewer reads exactly what is
scored. Automatic rule checks and model results are hints for where to look first; the
verdict is the reviewer's.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from piibench.datasets import challenge
from piibench.scoring import TITLE_WORDS

REVIEW_DIR = challenge.DEFAULT_PATH.parent / "review"
FIRST = REVIEW_DIR / "challenge_review.xlsx"
SECOND = REVIEW_DIR / "challenge_review_second.xlsx"
SETS = {"German": challenge.DEFAULT_PATH, "English": challenge.EN_PATH}
SECOND_PER_SET = 25
VERDICTS = ("OK", "FIX", "DROP")
NEGATIVE_SLICES = {
    "common_noun_negative",
    "english_word_negative",
    "email_org_negative",
    "street_place_negative",
}
COLUMNS = [
    ("ID", 16),
    ("Slice", 20),
    ("What the slice tests", 34),
    ("Text, names in [[brackets]]", 70),
    ("Rule check (automatic)", 34),
    ("Verdict", 10),
    ("Corrected text (only for FIX)", 60),
    ("Note", 34),
    ("Names leaked by models (hint)", 30),
]
INPUT_COLUMNS = {"Verdict", "Corrected text (only for FIX)", "Note"}

_MARK = re.compile(r"\[\[(.+?)\]\]", re.DOTALL)
_EDGE = " \t\n.,;:!?\"'()<>@"
_ORG_OR_PLACE = re.compile(
    r"^\s*(GmbH|AG|KG|SE|UG|e\.\s?V\.|& Co|Ltd|Inc|-?[Ss]tra(ß|ss)e|-?[Ss]tr\.|-?[Pp]latz|-?[Ww]eg|-?[Aa]llee)"
)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def slice_descriptions(readme: Path | None = None) -> dict[str, str]:
    """'| `slice` | description |' rows from data/challenge/README.md."""
    text = (readme or challenge.DEFAULT_PATH.with_name("README.md")).read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for m in re.finditer(r"^\| `(\w+)` \| (.+?) \|$", text, re.MULTILINE):
        out.setdefault(m.group(1), m.group(2).replace("**", ""))
    return out


def rule_checks(row: dict) -> list[str]:
    """Possible breaches of ANNOTATION.md in one marked text. Hints, not verdicts."""
    marked, hints = row["text"], []
    names = [(m.group(1), m.start(), m.end()) for m in _MARK.finditer(marked)]
    negative = row["slice"] in NEGATIVE_SLICES
    if negative and names:
        hints.append("negative slice, but a name is bracketed: intended?")
    if not negative and not names:
        hints.append("no name bracketed: fine if no person is meant")
    plain = _MARK.sub(lambda m: "\0" * len(m.group(0)), marked)  # blank out bracketed parts
    for name, start, end in names:
        first = name.split()[0].lower() if name.split() else ""
        if first in TITLE_WORDS:
            hints.append(f"title inside brackets: [[{name}]]")
        if re.search(r"['’]s$", name):
            hints.append(f"possessive 's inside brackets: [[{name}]]")
        if name[0] in _EDGE or (name[-1] in _EDGE and not re.search(r"(^|\s)\w\.$", name)):
            hints.append(f"space or punctuation at the edge: [[{name}]]")
        token_start = max(marked.rfind(c, 0, start) for c in " \n\t") + 1
        token_end = min(
            (i for i in (marked.find(c, end) for c in " \n\t") if i >= 0), default=len(marked)
        )
        if re.search(r"[^\s@\[]@[^\s@]", marked[token_start:token_end]):  # not a chat @mention
            hints.append(f"inside an e-mail address: [[{name}]]")
        if _ORG_OR_PLACE.match(marked[end:]):
            hints.append(f"followed by a company or street word: [[{name}]]")
        for part in {name, *name.split()}:
            part = part.strip(_EDGE)
            if len(part) >= 3 and part[0].isupper() and re.search(rf"\b{re.escape(part)}\b", plain):
                hints.append(f"'{part}' also appears without brackets")
    return list(dict.fromkeys(hints))


def leak_hints(dataset: str) -> dict[str, str]:
    """{text id: 'Name: leaked by k/n'} from the saved single-model predictions."""
    from piibench.report import PREDICTIONS, load_predictions
    from piibench.scoring import mention_outcomes

    docs = {
        d.id: d for d in challenge.load(SETS["German" if dataset == "challenge" else "English"])
    }
    runs = []
    for path in sorted(PREDICTIONS.glob(f"*/{dataset}.jsonl")):
        meta = path.with_suffix(".meta.json")
        if meta.exists():
            threshold = json.loads(meta.read_text())["model"]["default_threshold"]
            runs.append((load_predictions(path), threshold))
    out = {}
    for doc_id, d in docs.items():
        leaked = Counter()
        for preds, threshold in runs:
            for i, ok in enumerate(mention_outcomes(d, preds.get(doc_id, []), threshold)):
                leaked[i] += not ok
        parts = [
            f"{d.text[g.start : g.end]}: {leaked[i]}/{len(runs)}"
            for i, g in enumerate(d.gold)
            if leaked[i]
        ]
        out[doc_id] = "; ".join(parts)
    return out


# ---------------------------------------------------------------- export


def export(force: bool = False, seed: int = 0) -> list[Path]:
    from openpyxl import Workbook

    for path in (FIRST, SECOND):
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists and may hold review work; pass --force")
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    descriptions = slice_descriptions()
    data = {name: read_rows(path) for name, path in SETS.items()}
    hints = {"German": leak_hints("challenge"), "English": leak_hints("challenge-en")}

    first = Workbook()
    _instructions(first.active, second=False)
    for name, rows in data.items():
        _data_sheet(first.create_sheet(name), rows, descriptions, hints[name])
    first.save(FIRST)

    rng = random.Random(seed)
    second = Workbook()
    _instructions(second.active, second=True)
    for name, rows in data.items():
        picked = sorted(rng.sample(range(len(rows)), SECOND_PER_SET))
        _data_sheet(second.create_sheet(name), [rows[i] for i in picked], descriptions, hints[name])
    second.save(SECOND)
    return [FIRST, SECOND]


def _styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    thin = Side(style="thin", color="D0D0D0")
    return {
        "font": Font(name="Arial", size=10),
        "bold": Font(name="Arial", size=10, bold=True),
        "title": Font(name="Arial", size=14, bold=True),
        "head_fill": PatternFill("solid", fgColor="E7E7E7"),
        "input_fill": PatternFill("solid", fgColor="FFF2B3"),
        "wrap": Alignment(wrap_text=True, vertical="top"),
        "border": Border(top=thin, bottom=thin, left=thin, right=thin),
    }


def _instructions(ws, second: bool) -> None:
    st = _styles()
    ws.title = "How to review"
    lines = [
        ("Challenge set review" + (" (second reviewer)" if second else ""), "title"),
        ("", None),
        ("Reviewer name", "input"),
        ("Date finished", "input"),
        ("", None),
        ("What to do", "bold"),
        ("1. Open the German and English tabs. Each row is one short text.", None),
        ("2. Read the text in column D. Person names are wrapped in [[double brackets]].", None),
        ("3. Check the four points below, then pick a verdict in column F (yellow cells).", None),
        ("   OK = the text is fine as it is.", None),
        ("   FIX = something is wrong. Copy the text into column G and correct it there.", None),
        (
            "   DROP = the text can't be saved (unnatural, or doesn't test its slice). It will be removed.",
            None,
        ),
        (
            "4. Use the Note column for anything unclear. Fill in your name and date above when done.",
            None,
        ),
        ("", None),
        ("The four checks", "bold"),
        (
            "a. The German reads like real business mail in DE/AT/CH; the English like an international workplace in Germany.",
            None,
        ),
        ("b. Every person name is in [[brackets]], and nothing else is.", None),
        ("c. Brackets follow the rules below (ANNOTATION.md has the full list).", None),
        ("d. The text actually tests what its slice says (column C).", None),
        ("", None),
        ("Bracket rules, in short", "bold"),
        ("Titles and honorifics stay outside: Frau Dr. [[Anna Müller]], Ms. [[Becker]].", None),
        (
            "German genitive -s goes inside: [[Müllers]] Antrag. English 's stays outside: [[Jürgen]]'s laptop.",
            None,
        ),
        (
            "Initials go inside: [[A. Schmidt]], [[Jana K.]]. Chat @ stays outside: @[[Jana Schulz]].",
            None,
        ),
        (
            "Not names: e-mail addresses (jana.schulz@firma.de), companies (Müller GmbH), streets (Goethestraße), common nouns (der Koch).",
            None,
        ),
        ("", None),
        ("Hint columns (you don't need to fill these)", "bold"),
        (
            "E: automatic checks for likely rule breaks. Look at these rows first, but they can be false alarms.",
            None,
        ),
        (
            (
                "I: how many models leaked each name. A name almost every model leaks is worth a second look: is it really a name? "
                "But don't mark a text FIX just because models miss it."
            ),
            None,
        ),
        ("", None),
        ("Example of a FIX", "bold"),
    ]
    if second:
        lines.insert(
            7,
            (
                "These texts are a random sample. Review them without looking at the first review.",
                None,
            ),
        )
    for i, (text, kind) in enumerate(lines, 1):
        cell = ws.cell(row=i, column=1, value=text)
        cell.font = (
            st["title"]
            if kind == "title"
            else st["bold"]
            if kind in ("bold", "input")
            else st["font"]
        )
        if kind == "input":
            ws.cell(row=i, column=2).fill = st["input_fill"]
            ws.cell(row=i, column=2).border = st["border"]
    row = len(lines) + 1
    example = [
        ("Text", "Termin mit Frau [[Dr. Anna Müller]] am 14.05."),
        ("Verdict", "FIX"),
        ("Corrected text", "Termin mit Frau Dr. [[Anna Müller]] am 14.05."),
        ("Note", "Title was inside the brackets."),
    ]
    for label, value in example:
        ws.cell(row=row, column=1, value=label).font = st["bold"]
        ws.cell(row=row, column=2, value=value).font = st["font"]
        row += 1
    ws.column_dimensions["A"].width = 110
    ws.column_dimensions["B"].width = 60


def _data_sheet(ws, rows: list[dict], descriptions: dict[str, str], leaks: dict[str, str]) -> None:
    from openpyxl.worksheet.datavalidation import DataValidation

    st = _styles()
    for c, (header, width) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=1, column=c, value=header)
        cell.font, cell.fill, cell.alignment, cell.border = (
            st["bold"],
            st["head_fill"],
            st["wrap"],
            st["border"],
        )
        ws.column_dimensions[cell.column_letter].width = width
    for r, row in enumerate(rows, 2):
        values = [
            row["id"],
            row["slice"],
            descriptions.get(row["slice"], ""),
            row["text"],
            "\n".join(rule_checks(row)),
            None,
            None,
            None,
            leaks.get(row["id"], ""),
        ]
        for c, value in enumerate(values, 1):
            cell = ws.cell(row=r, column=c, value=value)
            cell.font, cell.alignment, cell.border = st["font"], st["wrap"], st["border"]
            if COLUMNS[c - 1][0] in INPUT_COLUMNS:
                cell.fill = st["input_fill"]
    verdict_col = [h for h, _ in COLUMNS].index("Verdict") + 1
    letter = ws.cell(row=1, column=verdict_col).column_letter
    dv = DataValidation(type="list", formula1=f'"{",".join(VERDICTS)}"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Verdict", error="Pick OK, FIX or DROP.")  # fmt: skip
    dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    ws.add_data_validation(dv)
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{ws.cell(row=1, column=len(COLUMNS)).column_letter}{len(rows) + 1}"


# ---------------------------------------------------------------- reading back


def read_sheet(path: Path) -> dict[str, dict[str, dict]]:
    """{set name: {text id: {"verdict", "corrected", "note", "text"}}}; reviewer info under "_meta"."""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True)
    out: dict[str, dict] = {}
    info = {
        r[0]: r[1]
        for r in wb["How to review"].iter_rows(min_row=1, max_row=6, values_only=True)
        if r[0]
    }
    out["_meta"] = {
        "reviewer": info.get("Reviewer name"),
        "date": str(info.get("Date finished") or ""),
    }
    headers = [h for h, _ in COLUMNS]
    for name in SETS:
        rows = {}
        for values in wb[name].iter_rows(min_row=2, values_only=True):
            if not values or not values[0]:
                continue
            v = dict(zip(headers, values, strict=False))
            rows[v["ID"]] = {
                "text": v["Text, names in [[brackets]]"],
                "verdict": (v["Verdict"] or "").strip().upper(),
                "corrected": v["Corrected text (only for FIX)"],
                "note": v["Note"],
            }
        out[name] = rows
    return out


def apply(path: Path | None = None, partial: bool = False) -> dict[str, Counter]:
    """Write FIX and DROP verdicts back to the JSONL files. Validates everything first."""
    sheet = read_sheet(path or FIRST)
    problems, plans = [], {}
    for name, src in SETS.items():
        rows, reviewed = read_rows(src), sheet[name]
        new_rows, counts = [], Counter()
        for row in rows:
            r = reviewed.get(row["id"])
            verdict = r["verdict"] if r else ""
            if verdict not in VERDICTS:
                if not partial:
                    problems.append(f"{name} {row['id']}: no verdict")
                counts["not reviewed"] += 1
                new_rows.append(row)
                continue
            if r["text"] != row["text"]:
                problems.append(f"{name} {row['id']}: the text changed since the sheet was made")
                continue
            counts[verdict] += 1
            if verdict == "DROP":
                continue
            if verdict == "FIX":
                fixed = (r["corrected"] or "").strip("\n")
                if not fixed or fixed == row["text"]:
                    problems.append(f"{name} {row['id']}: FIX without a changed corrected text")
                    continue
                try:
                    challenge.parse_markup(fixed)
                except ValueError as e:
                    problems.append(f"{name} {row['id']}: {e}")
                    continue
                row = row | {"text": fixed}
            new_rows.append(row)
        plans[src] = (new_rows, counts)
    if problems:
        raise ValueError("review sheet not applied:\n  " + "\n  ".join(problems))
    for src, (new_rows, _) in plans.items():
        src.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_rows), encoding="utf-8"
        )
    return {src.name: counts for src, (_, counts) in plans.items()} | {"_meta": sheet["_meta"]}


# ---------------------------------------------------------------- agreement


def _final_text(r: dict) -> str | None:
    if r["verdict"] == "DROP":
        return None
    return (r["corrected"] or "").strip("\n") if r["verdict"] == "FIX" else r["text"]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def agreement(first: Path | None = None, second: Path | None = None) -> dict:
    """Agreement on the texts both reviewers saw.

    - verdict: share of identical verdicts, and Cohen's kappa
    - names: F1 between the two reviewers' final name spans, over texts neither dropped
    """
    a, b = read_sheet(first or FIRST), read_sheet(second or SECOND)
    va, vb, matched, only_a, only_b = [], [], 0, 0, 0
    for name in SETS:
        for doc_id, rb in b[name].items():
            ra = a[name].get(doc_id)
            if not ra or ra["verdict"] not in VERDICTS or rb["verdict"] not in VERDICTS:
                continue
            va.append(ra["verdict"])
            vb.append(rb["verdict"])
            ta, tb = _final_text(ra), _final_text(rb)
            if ta is None or tb is None:
                continue
            sa = {(s.start, s.end) for s in challenge.parse_markup(ta)[1]}
            sb = {(s.start, s.end) for s in challenge.parse_markup(tb)[1]}
            if challenge.parse_markup(ta)[0] != challenge.parse_markup(tb)[0]:
                # the reviewers changed the wording differently: compare name strings instead
                sa = {challenge.parse_markup(ta)[0][s:e] for s, e in sa}
                sb = {challenge.parse_markup(tb)[0][s:e] for s, e in sb}
            matched += len(sa & sb)
            only_a += len(sa - sb)
            only_b += len(sb - sa)
    if not va:
        return {"texts": 0}
    f1 = 2 * matched / (2 * matched + only_a + only_b) if matched + only_a + only_b else 1.0
    return {
        "texts": len(va),
        "verdict_agreement": sum(x == y for x, y in zip(va, vb, strict=True)) / len(va),
        "verdict_kappa": cohen_kappa(va, vb),
        "name_f1": f1,
        "names_both": matched,
        "names_only_first": only_a,
        "names_only_second": only_b,
    }
