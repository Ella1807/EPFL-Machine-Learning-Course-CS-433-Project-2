"""Step 2 - build the human annotation workbooks from the review rows.

    python -m src.datasets.make_annotation_sheet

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

from src.utils.common import ANNOTATION, SEED, load_dataset

CLASS_OPTIONS = ["Hate", "Offensive (not hate)", "Normal", "Unsure", "Not usable"]
TARGET_OPTIONS = ["None", "Alawite", "Sunni", "Druze", "Kurdish", "Christian", "Shia", "Ismaili",
                  "Murshidi", "Bedouin / tribes", "Women", "Refugees / displaced", "Former regime supporters",
                  "Several groups", "Other (write in notes)"]
INCITEMENT_OPTIONS = ["0 - None", "1 - Implicit / dehumanising", "2 - Exclusion / discrimination",
                      "3 - Violence / threat"]

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F3864")
INPUT_FILL = PatternFill("solid", start_color="FFF2CC")
OPT_FILL = PatternFill("solid", start_color="EDEDED")
DONE_FILL = PatternFill("solid", start_color="E2EFDA")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
RTL = Alignment(wrap_text=True, vertical="top", horizontal="right", readingOrder=2)
TOP = Alignment(wrap_text=True, vertical="top")

# Annotate-tab layout: (header, width, kind, source field). kind: info | rtl | input | optional.
# Extra read-only info columns can be inserted after "type" (see build(extra_info=...)).
BASE_INFO = [("priority", 8, "info", "priority"), ("sample_id", 10, "info", "sample_id"),
             ("platform", 10, "info", "platform"), ("type", 9, "info", "text_type")]
TEXT_COLS = [("context (parent post / topic)", 45, "rtl", "context_post"), ("text", 70, "rtl", "text")]
INPUT_COLS = [("CLASS", 18, "input", None), ("TARGET", 20, "input", None),
              ("INCITEMENT (only if Hate)", 22, "input", None), ("notes", 30, "optional", None)]
OPTIONS = {"CLASS": CLASS_OPTIONS, "TARGET": TARGET_OPTIONS, "INCITEMENT (only if Hate)": INCITEMENT_OPTIONS}


def layout(extra_info=()):
    return BASE_INFO + [(h, w, "info", f) for h, f, w in extra_info] + TEXT_COLS + INPUT_COLS


def col_letter(cols, header):
    from openpyxl.utils import get_column_letter
    return get_column_letter([c[0] for c in cols].index(header) + 1)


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
        ("Yellow = required", "CLASS and TARGET for every row; INCITEMENT only for rows you marked Hate "
                              "(pick from the dropdowns)."),
        ("Grey = optional", "notes. Skip them if you are short on time."),
        ("Context", "Label ONLY the text column. For comments, read the parent post first: a reply can only be "
                    "hateful in context, but the parent post itself is not being labelled."),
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
    hdr = ["text", "CLASS", "TARGET", "INCITEMENT", "notes"]
    ex = ["الله يحمي سوريا وكل أهلها", "Normal", "None", "(leave empty: not Hate)", "general prayer, no group attacked"]
    for k, (h, v) in enumerate(zip(hdr, ex)):
        _cell(ws, f"A{r + 1 + k}", h, bold=True, color="595959")
        _cell(ws, f"B{r + 1 + k}", v, align=RTL if h == "text" else TOP,
              fill=INPUT_FILL if h in ("CLASS", "TARGET", "INCITEMENT") else None)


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
        ("Normal", "No hate or offensive language in the author's OWN stance: news reporting, political "
                   "criticism without group attack, and counterspeech. Reporting or condemning hate is not "
                   "endorsing it."),
        ("Unsure", "Ambiguous target, intent, sarcasm, or insufficient context. Fine to use - better than guessing."),
        ("Not usable", "Off-topic or unusable for the Syria hate-speech task (not Arabic, empty, spam, unreadable)."),
        ("", None),
        ("TARGET", None),
        ("Which group", "The group actually attacked (not the author's group) - it may differ from the "
                        "'searched group' column. 'None' if Normal or Offensive with no group. "
                        "'Several groups' if more than one; name them in notes."),
        ("", None),
        ("INCITEMENT (Hate rows only)", None),
        ("What it measures", "How far the text pushes readers towards ACTION against the group - not how insulting "
                             "it is. Pick the highest level present. Leave empty for non-Hate rows."),
        ("0 - None", "Hateful (stereotype, slur, insult) but no call or justification for any action."),
        ("1 - Implicit / dehumanising", "Prepares the ground for violence without calling for it: group described "
                                        "as animals, disease, traitors, a threat; 'they deserve what happens to "
                                        "them'; celebrating or justifying past violence against them."),
        ("2 - Exclusion / discrimination", "Calls to expel, displace, boycott, segregate or deny rights to the "
                                           "group ('no place for them here', 'kick them out of the town')."),
        ("3 - Violence / threat", "Explicit call or threat of physical or sexual violence or killing ('kill them', "
                                  "'we will rape...', 'slaughter'), including religious verses used as a call "
                                  "to fight the group."),
        ("", None),
        ("Tricky cases", None),
        ("Political vs group", "'The regime killed people' = Normal (criticism). 'Alawites are all regime "
                               "killers' = Hate (collective blame on a sect)."),
        ("Words like فلول / شبيحة", "Judge the use. Naming a militia's actions may be Normal; using the word to "
                                     "brand a whole community or call for its expulsion is Hate."),
        ("Religious text", "Quoting scripture is Normal unless it's used against a group - then Hate, "
                           "usually INCITEMENT 3 if it calls to fight them."),
    ]
    for i, (k, v) in enumerate(rows, start=1):
        if v is None:
            _cell(ws, f"A{i}", k, bold=True, size=12, color="1F3864")
        else:
            _cell(ws, f"A{i}", k, bold=True, align=TOP)
            _cell(ws, f"B{i}", v, align=TOP)


def annotate_sheet(wb, df: pd.DataFrame, cols):
    ws = wb.create_sheet("Annotate")
    for j, (h, w, kind, _) in enumerate(cols, start=1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[1].height = 32
    first_input = col_letter(cols, "CLASS")
    ws.freeze_panes = f"{first_input}2"
    last_col = col_letter(cols, cols[-1][0])
    ws.auto_filter.ref = f"A1:{last_col}{len(df) + 1}"

    for i, r in enumerate(df.to_dict("records"), start=2):
        for j, (h, _, kind, field) in enumerate(cols, start=1):
            v = r.get(field) if field else None
            if v is None or (isinstance(v, float) and pd.isna(v)):
                v = None
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=11 if h == "text" else 10)
            c.alignment = RTL if kind == "rtl" else TOP
            c.border = THIN
            if kind == "input":
                c.fill = INPUT_FILL
            elif kind == "optional":
                c.fill = OPT_FILL
        n_chars = max(len(str(r.get("text") or "")), len(str(r.get("context_post") or "")) // 2)
        ws.row_dimensions[i].height = min(400, max(30, 15 * (n_chars // 75 + 1)))

    last = len(df) + 1
    lists = wb.create_sheet("Lists")
    for k, (header, opts) in enumerate(OPTIONS.items()):
        # options live on a hidden sheet, so long lists don't hit Excel's 255-char limit
        lc = "ABC"[k]
        for n, o in enumerate(opts, start=1):
            lists[f"{lc}{n}"] = o
        dv = DataValidation(type="list", formula1=f"=Lists!${lc}$1:${lc}${len(opts)}", allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Please choose a value from the dropdown.")
        ws.add_data_validation(dv)
        col = col_letter(cols, header)
        dv.add(f"{col}2:{col}{last}")
    lists.sheet_state = "hidden"

    cl, tl = col_letter(cols, "CLASS"), col_letter(cols, "TARGET")
    text_col = col_letter(cols, "text")
    # green row once CLASS and TARGET are both filled
    ws.conditional_formatting.add(f"A2:{text_col}{last}", FormulaRule(
        formula=[f'AND(${cl}2<>"",${tl}2<>"")'], fill=DONE_FILL))
    return last


def progress_sheet(wb, last, cols):
    ws = wb.create_sheet("Progress", 1)
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 12
    _cell(ws, "A1", "Progress (updates automatically)", bold=True, size=12)
    cl, tl, il = (col_letter(cols, h) for h in ("CLASS", "TARGET", "INCITEMENT (only if Hate)"))
    rng = f"Annotate!${cl}$2:${cl}${last}"
    rows = [("Rows in sheet", f"=COUNTA(Annotate!$B$2:$B${last})"),
            ("Rows with CLASS filled", f"=COUNTA({rng})"),
            ("Share done", "=IF(B3=0,0,B4/B3)")]
    rows += [(f"  of which {o}", f'=COUNTIF({rng},"{o}")') for o in CLASS_OPTIONS]
    rows += [("Rows with CLASS but no TARGET",
              f'=SUMPRODUCT(({rng}<>"")*(Annotate!${tl}$2:${tl}${last}=""))'),
             ("Hate rows with no INCITEMENT",
              f'=SUMPRODUCT(({rng}="Hate")*(Annotate!${il}$2:${il}${last}=""))')]
    rows += [(f"  INCITEMENT {o}", f'=COUNTIF(Annotate!${il}$2:${il}${last},"{o}")') for o in INCITEMENT_OPTIONS]
    for i, (k, f) in enumerate(rows, start=3):
        _cell(ws, f"A{i}", k, bold=i < 6)
        c = _cell(ws, f"B{i}", f)
        if k == "Share done":
            c.number_format = "0%"


def build(df: pd.DataFrame, path, annotator: str, extra_info=()):
    """extra_info: read-only columns shown after 'type', as (header, field, width)."""
    cols = layout(extra_info)
    wb = Workbook()
    instructions_sheet(wb, len(df), annotator)
    codebook_sheet(wb)
    last = annotate_sheet(wb, df, cols)
    progress_sheet(wb, last, cols)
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


def main_enriched(blind_path: str, review_path: str):
    """Teammate's enriched 400 (5 searched groups, parent posts for comments).

    Two sheets, SAME rows in the SAME order (so two people's labels line up):
      *_blind.xlsx  : no AI information (independent blind annotation)
      *_review.xlsx : also shows the AI label, review status and lexical score (review/correct mode)
    Rows are interleaved by searched group x platform, so any prefix covers every group.
    """
    blind = pd.read_excel(blind_path, sheet_name="Annotation", dtype={"sample_id": str})
    review = pd.read_excel(review_path, sheet_name="Annotation", dtype={"sample_id": str})
    if list(blind.sample_id) != list(review.sample_id):
        raise SystemExit("blind and review files don't contain the same rows in the same order")
    if blind[["human_label", "target_group"]].notna().any().any():
        print("note: some human labels are already filled in the source - they are NOT copied over")
    df = review.rename(columns={"text_to_label": "text", "parent_post_context": "context_post"})
    df["_stratum"] = df.searched_group.astype(str) + "|" + df.platform.astype(str)
    df = priority_order(df, key="_stratum")
    df.insert(0, "priority", range(1, len(df) + 1))

    ANNOTATION.mkdir(exist_ok=True)
    group = [("searched group", "searched_group", 14)]
    build(df, ANNOTATION / "HateWatch_enriched_400_blind.xlsx", "- enriched 400, blind", group)
    build(df, ANNOTATION / "HateWatch_enriched_400_review.xlsx", "- enriched 400, review (AI shown)",
          group + [("AI label (provisional)", "ai_label", 12), ("AI review status", "ai_review_status", 14),
                   ("lexical score", "lexical_score", 9)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enriched", nargs=2, metavar=("BLIND_XLSX", "REVIEW_XLSX"),
                    help="build the sheets from the teammate's enriched blind/review workbooks")
    a = ap.parse_args()
    if a.enriched:
        main_enriched(*a.enriched)
    else:
        main()
