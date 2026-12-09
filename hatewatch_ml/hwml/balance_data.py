"""Undersample L-HSAB only. Import balance_training_set after splitting folds.
Running as a module exports a descriptive balanced pool, not a CV training set.
"""
from pathlib import Path
import pandas as pd
import re
import unicodedata

PROCESSED = Path(__file__).resolve().parents[1] / 'data' / 'processed'
SEED = 42



# Textual relevance, not inferred nationality or physical location.
SYRIA = r"سوري[ةه]?|سوري[يو]ن|سوريين|سوريات|سوريا|الشام|دمشق|حلب|حمص|حماه|حماة|ادلب|درعا|السويداء|سويدا|اللاذقي[هة]|طرطوس|دير الزور|ديرالزور|الرقة|الحسكة|القامشلي|الغوطة|عفرين|بشار الاسد|حافظ الاسد|نظام الاسد|الجيش السوري|الثورة السورية|المعارضة السورية|سوريا|syria|syrian"
LEBANON = r"لبنان|لبناني[ةه]?|لبنانيين|لبنانيون|بيروت|جبران باسيل|باسيل|وئام وهاب|سعد الحريري|رفيق الحريري|نبيه بري|ميشال عون|سمير جعجع|وليد جنبلاط|تيار المستقبل|التيار الوطني الحر|القوات اللبنانية|لبنان|lebanon|lebanese"

def normalize_for_relevance(text):
    text = unicodedata.normalize('NFKC', str(text)).lower()
    text = re.sub(r'[\u064b-\u065f\u0670\u0640]', '', text)
    return text.translate(str.maketrans('أإآٱىة', 'اااايه'))


def compile_terms(pattern):
    # Allow common attached Arabic conjunctions/prepositions.
    return re.compile(r'(?<!\w)(?:[وفبلك]{0,2})?(?:' + normalize_for_relevance(pattern) + r')(?!\w)')


SYRIA_RE = compile_terms(SYRIA)
LEBANON_RE = compile_terms(LEBANON)


def relevance(text):
    text = normalize_for_relevance(text)
    sy = bool(SYRIA_RE.search(text))
    lb = bool(LEBANON_RE.search(text))
    if sy and not lb:
        return 'syria_reference'
    if sy and lb:
        return 'mixed_reference'
    if lb:
        return 'lebanon_only_reference'
    return 'no_explicit_reference'


def select_relevant(candidates, n, seed):
    # Preserve random sampling within each relevance tier.
    parts = []
    for tier in ('syria_reference', 'mixed_reference', 'no_explicit_reference'):
        subset = candidates[candidates['relevance'].eq(tier)]
        take = min(n, len(subset))
        parts.append(subset.sample(n=take, random_state=seed))
        n -= take
    if n:
        print(f'Warning: {n} slots left empty rather than selecting Lebanon-only references.')
    return pd.concat(parts)


def balance_training_set(train_df, seed=SEED):
    """Keep all eligible Phoenix rows and all hate; sample L-HSAB negatives.

    Target 50/25/25 (hate/offensive/normal), within integer rounding.
    If protected rows or insufficient candidates prevent the target, keep
    protected rows and report the achieved distribution instead.
    Pass only the training partition, never validation or test rows.
    """
    required = {'sample_id', 'dataset_origin', 'split', 'label_3class'}
    missing = required - set(train_df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = train_df.loc[train_df['split'].eq('pool')].copy()
    if not df['dataset_origin'].isin(['phoenix', 'lhsab']).all():
        raise ValueError('Unexpected dataset origin')
    df['label_3class'] = pd.to_numeric(df['label_3class'], errors='raise')
    if not df['label_3class'].isin([0, 1, 2]).all():
        raise ValueError('Unexpected or missing eligible label')
    if not df['sample_id'].is_unique:
        raise ValueError('Duplicate sample IDs')
    df['relevance'] = df['text'].map(relevance)
    protected = df[df['dataset_origin'].eq('phoenix') | df['label_3class'].eq(2)]
    n_hate = int(df['label_3class'].eq(2).sum())
    if n_hate == 0:
        raise ValueError('No hate examples in training partition')
    targets = {0: n_hate // 2, 1: n_hate - n_hate // 2}
    parts = [protected]
    for label, target in targets.items():
        n_kept = int(protected['label_3class'].eq(label).sum())
        candidates = df[df['dataset_origin'].eq('lhsab') & df['label_3class'].eq(label)]
        n = min(len(candidates), max(0, target - n_kept))
        if n_kept + n != target:
            print(f'Warning: class {label}: target {target}, achieved {n_kept + n}')
        parts.append(select_relevant(candidates, n, seed + label))
    balanced = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    assert set(protected.sample_id).issubset(set(balanced.sample_id))
    assert balanced.sample_id.is_unique
    return balanced


def print_distribution(df):
    print(pd.crosstab(df.dataset_origin, df.label_3class).rename(
        columns={0: 'Normal', 1: 'Offensive', 2: 'Hate'}))
    print('Total:', len(df))
    if 'relevance' in df:
        print(pd.crosstab(df.loc[df.dataset_origin.eq('lhsab'), 'label_3class'], df.loc[df.dataset_origin.eq('lhsab'), 'relevance']))


def main():
    df = pd.read_csv(PROCESSED / 'dataset_combined.csv', encoding='utf-8-sig')
    pool = df[df.split.eq('pool')]
    print('Before undersampling:')
    print_distribution(pool)
    balanced = balance_training_set(pool)
    print('\nAfter undersampling:')
    print_distribution(balanced)
    output = PROCESSED / 'dataset_combined_balanced.csv'
    balanced.to_csv(output, index=False, encoding='utf-8-sig')
    print('\nSaved to:', output)
    # Export only the L-HSAB rows selected for the combined pool,
    # using the original two-column format and three textual labels.
    twitter = balanced.loc[balanced.dataset_origin.eq('lhsab')].copy()
    export = pd.DataFrame({
        'Tweet': twitter['text'],
        'Class': twitter['label_3class'].map({0: 'normal', 1: 'abusive', 2: 'hate'})
    })
    twitter_output = PROCESSED / 'lhsab_balanced.csv'
    export.to_csv(twitter_output, index=False, encoding='utf-8-sig')
    print('Saved to:', twitter_output)
    print(export['Class'].value_counts())
    review = twitter[['text', 'label_3class', 'relevance']].rename(columns={'text': 'Tweet', 'label_3class': 'Class'}).copy()
    review['Class'] = review['Class'].map({0: 'normal', 1: 'abusive', 2: 'hate'})
    review.to_csv(PROCESSED / 'lhsab_relevance_review.csv', index=False, encoding='utf-8-sig')
    print('Descriptive pool only: for CV, balance each training fold separately.')


if __name__ == '__main__':
    main()
