"""Step 2 - build the human annotation workbooks from the review rows.

    python -m hwml.make_annotation_sheet

Writes:
    annotation/HateWatch_annotation_400.xlsx   all 400 review rows: the 200 test rows FIRST,
                                               then the 200 extra rows (human training labels)
    annotation/HateWatch_annotation_200.xlsx   the 200 test rows only - identical to the first
                                               200 rows of the 400 sheet. Give it to a second
                                               annotator to measure agreement (Cohen's kappa).
    annotation/provisional_labels_5class.csv   the AI labels, kept OUT of the sheets

Design choices:
  * AI labels are HIDDEN (blind review), and the partial English translations are left out
    because they exist almost only for hateful rows - they would hint at the answer.
  * Within each block, rows are interleaved by AI label, so any prefix is balanced.
    If the annotator stops after 200 rows, the whole test set is done.
"""
from __future__ import annotations

import argparse
from itertools import zip_longest

import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from .common import ANNOTATION, SEED, load_dataset

CLASS_OPTIONS = ["Hate", "Offensive (not hate)", "Normal", "Unsure", "Not usable"]
TARGET_OPTIONS = ["None", "Alawite", "Sunni", "Druze", "Kurdish", "Christian", "Shia", "Ismaili",
                  "Murshidi", "Bedouin / tribes", "Women", "Refugees / displaced", "Former regime supporters",
                  "Several groups", "Other (write in notes)"]
STANCE_OPTIONS = ["Endorses / expresses", "Reports / quotes", "Condemns", "Unclear"]

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F3864")
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
OPT_FILL = PatternFill("solid", start_color="EDEDED")
DONE_FILL = PatternFill("solid", start_color="E2EFDA")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
RTL = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
TOP = Alignment(wrap_text=True, vertical="top")

COLUMNS = [
    # header, width, kind
    ("priority", 8, "info"),
    ("sample_id", 10, "info"),
    ("platform", 10, "info"),
    ("type", 9, "info"),
    ("context (parent post / topic)", 40, "rtl"),
    ("text", 70, "rtl"),
    ("CLASS", 18, "input"),
    ("TARGET", 20, "input"),
    ("STANCE (only if Hate/Offensive)", 20, "optional"),
    ("notes", 30, "optional"),
]
CLASS_COL, TARGET_COL, STANCE_COL = "G", "H", "I"


def priority_order(rows: pd.DataFrame, key: str = "ai_5class") -> pd.DataFrame:
    """Interleave AI-label buckets round-robin so every prefix of the list is balanced."""
    buckets = [g.sample(frac=1, random_state=SEED) for _, g in rows.groupby(key)]
    out = [r for tup in zip_longest(*[list(b.itertuples(index=False)) for b in buckets]) for r in tup if r]
    return pd.DataFrame(out, columns=rows.columns)


def _cell(ws, ref, value, bold=False, size=10, color=None, fill=None, align=None):
    c = ws[ref]
    c.value = value
    c.font = Font(name=FONT, bold=bold, size=size, color=color)
    if fill:
        c.fill = fill
    if align:
        c.alignment = align
    return c


def instructions_sheet(wb, n_rows, annotator):
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 95
    _cell(ws, "A1", f"HateWatch Syria - annotation sheet {annotator}", bold=True, size=14)
    lines = [
        ("What to do", f"Go to the 'Annotate' tab and fill the yellow columns, starting at priority 1. "
                       f"There are {n_rows} rows; the order is balanced, so even the first 50-100 rows are useful."),
        ("Time", "Aim for 20-30 seconds per row. Use your first judgement; use 'Unsure' rather than agonising."),
        ("Yellow = required", "CLASS and TARGET (pick from the dropdown)."),
        ("Grey = optional", "STANCE and notes. Skip them if you are short on time."),
        ("Context", "For comments, read the context column first: a reply can only be hateful in context."),
        ("Don't look things up", "Judge the text as a Syrian reader would. Don't search the web for the author."),
        ("Progress", "The 'Progress' tab counts what you've done. Save often; the file stays on your machine."),
        ("Privacy", "Restricted internal use. Do not share or upload this file outside the team."),
        ("Definitions", "See the 'Codebook' tab - read it once before starting (3 minutes)."),
    ]
    for i, (k, v) in enumerate(lines, start=3):
        _cell(ws, f"A{i}", k, bold=True)
        _cell(ws, f"B{i}", v, align=TOP)
    r = len(lines) + 5
    _cell(ws, f"A{r}", "Example row (invented)", bold=True)
    hdr = ["text", "CLASS", "TARGET", "STANCE", "notes"]
    ex = ["الله يحمي سوريا وكل أهلها", "Normal", "None", "", "general prayer, no group attacked"]
    for k, (h, v) in enumerate(zip(hdr, ex)):
        _cell(ws, f"A{r + 1 + k}", h, bold=True, color="595959")
        _cell(ws, f"B{r + 1 + k}", v, align=RTL if h == "text" else TOP,
              fill=INPUT_FILL if h in ("CLASS", "TARGET") else None)


def codebook_sheet(wb):
    ws = wb.create_sheet("Codebook")
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 100
    rows = [
        ("CLASS", None),
        ("Hate", "Identity-based attack, degrading stereotype, discrimination or incitement. Targets a group "
                 "(or a person BECAUSE of their group) defined by religion/sect, ethnicity, origin, gender, "
                 "or perceived political affiliation as a group (e.g. 'all Alawites are...', 'X are dogs', "
                 "calls to expel a community). Coded slurs count."),
        ("Offensive (not hate)", "Insult or abuse not clearly based on protected identity "
                                 "(e.g. insulting one named politician for their actions, swearing)."),
        ("Normal", "Usable text without hate or offensive language, including news reporting, political "
                   "criticism without group attack, and counterspeech (posts that CONDEMN hate)."),
        ("Unsure", "Ambiguous target, intent, sarcasm, or insufficient context. Fine to use - better than guessing."),
        ("Not usable", "Off-topic or unusable for the Syria hate-speech task (not Arabic, empty, spam, unreadable)."),
        ("", None),
        ("TARGET", None),
        ("Which group", "The group being attacked (not the author's group). 'None' if Normal or Offensive "
                        "with no group. 'Several groups' if more than one; name them in notes."),
        ("", None),
        ("STANCE (optional)", None),
        ("Endorses / expresses", "The author says or agrees with the hateful content."),
        ("Reports / quotes", "The author reports or quotes someone else's hate, neutrally."),
        ("Condemns", "The author quotes hate in order to reject it. NB: a post that condemns hate is "
                     "usually CLASS = Normal; only use this when you marked Hate/Offensive and want to flag it."),
        ("", None),
        ("Tricky cases", None),
        ("Political vs group", "'The regime killed people' = Normal (criticism). 'Alawites are all regime "
                               "killers' = Hate (collective blame on a sect)."),
        ("Words like فلول / شبيحة", "Judge the use. Naming a militia's actions may be Normal; using the word to "
                                     "brand a whole community or call for its expulsion is Hate."),
        ("Religious text", "Quoting scripture is Normal unless it's used to call for violence against a group."),
    ]
    for i, (k, v) in enumerate(rows, start=1):
        if v is None:
            _cell(ws, f"A{i}", k, bold=True, size=12, color="1F3864")
        else:
            _cell(ws, f"A{i}", k, bold=True, align=TOP)
            _cell(ws, f"B{i}", v, align=TOP)


def annotate_sheet(wb, df: pd.DataFrame):
    ws = wb.create_sheet("Annotate")
    for j, (h, w, kind) in enumerate(COLUMNS, start=1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "G2"
    ws.auto_filter.ref = f"A1:J{len(df) + 1}"

    for i, r in enumerate(df.itertuples(index=False), start=2):
        ctx = r.context_post if isinstance(r.context_post, str) else ""
        vals = [r.priority, r.sample_id, r.platform, r.text_type, ctx, r.text, None, None, None, None]
        for j, v in enumerate(vals, start=1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=11 if j == 6 else 10)
            kind = COLUMNS[j - 1][2]
            c.alignment = RTL if kind == "rtl" else TOP
            c.border = THIN
            if kind == "input":
                c.fill = INPUT_FILL
            elif kind == "optional":
                c.fill = OPT_FILL
        n_chars = len(str(r.text))
        ws.row_dimensions[i].height = min(400, max(30, 15 * (n_chars // 75 + 1)))

    last = len(df) + 1
    for col, opts in ((CLASS_COL, CLASS_OPTIONS), (TARGET_COL, TARGET_OPTIONS), (STANCE_COL, STANCE_OPTIONS)):
        # list lives on a hidden sheet, so long option lists don't hit Excel's 255-char limit
        lists = wb["Lists"] if "Lists" in wb.sheetnames else wb.create_sheet("Lists")
        lc = {CLASS_COL: "A", TARGET_COL: "B", STANCE_COL: "C"}[col]
        for k, o in enumerate(opts, start=1):
            lists[f"{lc}{k}"] = o
        dv = DataValidation(type="list", formula1=f"=Lists!${lc}$1:${lc}${len(opts)}", allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Please choose a value from the dropdown.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    wb["Lists"].sheet_state = "hidden"

    # green row once CLASS and TARGET are both filled
    ws.conditional_formatting.add(f"A2:F{last}", FormulaRule(
        formula=[f'AND(${CLASS_COL}2<>"",${TARGET_COL}2<>"")'], fill=DONE_FILL))
    return last


def progress_sheet(wb, last):
    ws = wb.create_sheet("Progress", 1)
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 12
    _cell(ws, "A1", "Progress (updates automatically)", bold=True, size=12)
    rng = f"Annotate!${CLASS_COL}$2:${CLASS_COL}${last}"
    rows = [("Rows in sheet", f"=COUNTA(Annotate!$B$2:$B${last})"),
            ("Rows with CLASS filled", f"=COUNTA({rng})"),
            ("Share done", "=IF(B3=0,0,B4/B3)")]
    rows += [(f"  of which {o}", f'=COUNTIF({rng},"{o}")') for o in CLASS_OPTIONS]
    rows += [("Rows with CLASS but no TARGET",
              f'=SUMPRODUCT(({rng}<>"")*(Annotate!${TARGET_COL}$2:${TARGET_COL}${last}=""))')]
    for i, (k, f) in enumerate(rows, start=3):
        _cell(ws, f"A{i}", k, bold=i < 6)
        c = _cell(ws, f"B{i}", f)
        if k == "Share done":
            c.number_format = "0%"


def build(df: pd.DataFrame, path, annotator: str):
    wb = Workbook()
    instructions_sheet(wb, len(df), annotator)
    codebook_sheet(wb)
    last = annotate_sheet(wb, df)
    progress_sheet(wb, last)
    wb.active = wb.sheetnames.index("Instructions")
    wb.save(path)
    print(f"wrote {path.relative_to(path.parents[1])}  ({len(df)} rows)")


def main():
    ds = load_dataset()
    test = priority_order(ds[ds.review == "test"])
    extra = priority_order(ds[ds.review == "extra"])
    ordered = pd.concat([test, extra], ignore_index=True)
    ordered.insert(0, "priority", range(1, len(ordered) + 1))
    ANNOTATION.mkdir(exist_ok=True)
    build(ordered, ANNOTATION / "HateWatch_annotation_400.xlsx",
          "- 400 rows (rows 1-200 = test set, do these first)")
    build(ordered.head(len(test)), ANNOTATION / "HateWatch_annotation_200.xlsx", "- 200 rows (test set)")
    ordered[["priority", "sample_id", "review", "ai_5class", "ai_source"]].to_csv(
        ANNOTATION / "provisional_labels_5class.csv", index=False)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
