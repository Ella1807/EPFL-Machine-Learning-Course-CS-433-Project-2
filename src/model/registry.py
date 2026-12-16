"""Supported pretrained model identifiers."""

INITS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "hayaa": "youssefreda9/HAYAA",
    "levantine": "amitca71/marbertv2-levantine-incitement-detector",
}

# Models used as-is (no fine-tuning): name -> (Hugging Face id, {variant: keywords of the label names
# that count as hate}). Check the label names against each model card.
ZERO_SHOT = {
    "hayaa": ("youssefreda9/HAYAA", {"": ["toxic", "offens", "hate", "label_1"]}),
    "levantine": ("amitca71/marbertv2-levantine-incitement-detector",
                  {"strict": ["incit", "label_2"],                       # incitement only
                   "broad": ["incit", "abus", "label_1", "label_2"]}),   # abusive or incitement
}
