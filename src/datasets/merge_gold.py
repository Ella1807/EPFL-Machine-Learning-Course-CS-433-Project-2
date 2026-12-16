"""Read filled human annotation sheets into gold labels (used by prepare_combined).

`read_sheet(path)` returns one row per labelled message: sample_id, class (5 categories),
target (standardised group name), incitement (0-3) and notes. Rows with an empty class are dropped.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


# sheet header -> gold column (older sheets had STANCE instead of INCITEMENT)
COLS = {"sample_id": "sample_id", "CLASS": "class", "TARGET": "target",
        "INCITEMENT (only if Hate)": "incitement", "STANCE (only if Hate/Offensive)": "stance", "notes": "notes"}

# free-typed / dropdown target names -> one name per group
TARGETS = {
    "alawite": "Alawites", "alawites": "Alawites", "alawite women": "Alawites",
    "sunni": "Sunnis", "sunnis": "Sunnis",
    "druze": "Druze", "druze militias": "Druze",
    "kurdish": "Kurds", "kurds": "Kurds",
    "christian": "Christians", "christians": "Christians",
    "shia": "Shia", "shias": "Shia", "ismaili": "Ismailis", "murshidi": "Murshidis",
    "bedouin / tribes": "Bedouins / Tribes", "bedouins / tribes": "Bedouins / Tribes",
    "women": "Women", "refugees / displaced": "Refugees / displaced",
    "former regime supporters": "Former regime supporters",
    "several groups": "Several groups", "none": None,
}


def std_target(v):
    """Map a free-typed or dropdown target name to one standard group name."""
    if not isinstance(v, str) or not v.strip():
        return None
    return TARGETS.get(v.strip().lower(), v.strip())


def incitement_level(v):
    """Read the leading 0-3 digit of an incitement answer; NaN when missing."""
    m = re.match(r"\s*([0-3])", str(v))
    return int(m.group(1)) if m else np.nan


def read_sheet(path) -> pd.DataFrame:
    """Load the "Annotate" sheet of a filled workbook and standardise its columns."""
    df = pd.read_excel(path, sheet_name="Annotate", dtype={"sample_id": str})
    df = df.rename(columns=COLS)[[v for k, v in COLS.items() if k in df.columns]]
    for c in ("class", "target", "incitement", "notes"):
        if c in df:
            df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    df = df[df["class"].notna()].copy()
    df["target_raw"] = df.get("target")
    df["target"] = df["target_raw"].map(std_target) if "target" in df else None
    df["incitement"] = df["incitement"].map(incitement_level) if "incitement" in df else np.nan
    return df
