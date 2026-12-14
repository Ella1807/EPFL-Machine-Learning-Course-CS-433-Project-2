"""Original light normalisation and deduplication key."""
import re
import numpy as np

# ---------------------------------------------------------------- cleaning
# Light normalisation only. MARBERT was pre-trained on raw tweets, so we keep
# emojis, dialect spelling and hamza/alef variants. We only:
#   - map the export's masks to the tokens MARBERT saw in pre-training (USER, URL)
#   - strip tatweel and Quranic/diacritic marks
#   - collapse letters repeated 3+ times (جمييييل -> جمييل)
#   - collapse whitespace
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    t = str(text)
    t = t.replace("[USER]", " USER ").replace("[URL]", " URL ").replace("[NUMBER]", " NUM ")
    t = re.sub(r"@\w+", " USER ", t)
    t = re.sub(r"https?://\S+", " URL ", t)
    t = t.replace(_TATWEEL, "")
    t = _DIACRITICS.sub("", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _SPACES.sub(" ", t).strip()


def dedupe_key(text: str) -> str:
    """Aggressive key used only to detect (near-)duplicates, never fed to models."""
    t = re.sub(r"\b(USER|URL|NUM)\b", "", text)
    t = re.sub(r"[إأآا]", "ا", t)
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[^\w]", "", t)
    return t[:200]
