"""Prepare Phoenix + L-HSAB without overwriting the original experiment files.
Run from hatewatch_ml: python -m hwml.prepare_combined
"""
from hashlib import sha256

import pandas as pd
import numpy as np

from .common import DATA, PROCESSED, ANNOTATION, clean_text, dedupe_key, five_to, human_label
from .merge_gold import read_sheet

RAW = DATA / 'raw'


def preprocess(df):
    df = df.copy()
    df['clean_text'] = df.text.map(clean_text)
    df['clean_context'] = df.context_post.map(clean_text)
    df['dkey'] = df.clean_text.map(dedupe_key)
    df['context_key'] = df.clean_context.map(dedupe_key)
    df['split'] = 'pool'
    df.loc[df.clean_text.str.len().lt(3) | df.dkey.eq(''), 'split'] = 'excluded'
    return df


def load_phoenix():
    review = pd.read_excel(RAW / 'HateWatch_enriched_400_review.xlsx',
                           sheet_name='Annotate', dtype={'sample_id': str})
    path = ANNOTATION / 'HateWatch_completed_400_Marlene.xlsx'
    human = pd.read_excel(path, sheet_name='Annotate', dtype={'sample_id': str})
    assert review.sample_id.is_unique and human.sample_id.is_unique
    assert set(review.sample_id) == set(human.sample_id), 'Different sample IDs'
    assert review.set_index('sample_id').text.sort_index().equals(
        human.set_index('sample_id').text.sort_index()), 'Text mismatch'
    gold = read_sheet(path)
    gold['label_binary'] = gold['class'].map(lambda v: human_label(v, 'binary'))
    gold['label_3class'] = gold['class'].map(lambda v: human_label(v, '3class'))
    gold.loc[gold['class'].str.lower().ne('hate'), 'incitement'] = np.nan
    gold['annotator'] = 'Marlene'
    df = review.rename(columns={'type': 'text_type', 'searched group': 'searched_group',
                                'context (parent post / topic)': 'context_post',
                                'AI label (provisional)': 'ai_5class'})
    df = df[['sample_id', 'platform', 'text_type', 'searched_group', 'text', 'context_post', 'ai_5class']].copy()
    df['dataset_origin'] = 'phoenix'
    df['source'] = 'enriched'
    df['ai_source'] = 'enriched (AI)'
    df['ai_5class'] = df.ai_5class.astype('string').str.strip().str.lower()
    for scheme in ('binary', '3class'):
        df['ai_' + scheme] = df.ai_5class.map(lambda v: five_to(v, scheme))
    df = df.merge(gold[['sample_id', 'class', 'label_binary', 'label_3class']], on='sample_id', how='left')
    is_h = df.sample_id.isin(gold.sample_id)
    df['label_source'] = np.where(is_h, 'human', 'ai')
    for scheme in ('binary', '3class'):
        df.loc[~is_h, 'label_' + scheme] = df.loc[~is_h, 'ai_' + scheme]
    df['label_original'] = df['class'].where(is_h, df.ai_5class)
    df = preprocess(df)
    # The review files lack post_id: approximate thread IDs from parent text.
    parent = df.context_key.where(df.text_type.eq('comment'), df.dkey)
    df['group'] = ['phoenix:' + sha256(k.encode()).hexdigest() if k else 'row:' + sid
                   for k, sid in zip(parent, df.sample_id)]
    # Same policy as the existing code: first normalized duplicate survives.
    df.loc[df.dkey.duplicated() & df.dkey.ne(''), 'split'] = 'excluded'
    df.loc[df.label_binary.isna(), 'split'] = 'excluded'
    df['evaluation_eligible'] = df.label_source.eq('human') & df.split.eq('pool')
    return df, gold


def load_lhsab(phoenix):
    path = RAW / 'L-HSAB.tsv'
    if not path.exists():
        path = RAW / 'L-HSAB'
    df = pd.read_csv(path, sep='\t', encoding='utf-8').rename(columns={'Tweet': 'text', 'Class': 'label_original'})
    df['sample_id'] = ['LHSAB-%05d' % (i + 1) for i in range(len(df))]
    df['dataset_origin'] = 'lhsab'
    df['source'] = 'lhsab'
    df['platform'] = 'x'
    df['text_type'] = 'unknown'
    df['context_post'] = ''
    df['searched_group'] = pd.NA
    df['label_source'] = 'human'
    df['label_original'] = df.label_original.str.strip().str.lower()
    df['class'] = df.label_original.map({'normal': 'normal', 'abusive': 'offensive', 'hate': 'hate'})
    assert df['class'].notna().all(), 'Unexpected L-HSAB label'
    for scheme in ('binary', '3class'):
        df['label_' + scheme] = df['class'].map(lambda v: five_to(v, scheme))
        df['ai_' + scheme] = np.nan
    df = preprocess(df)
    df['group'] = 'lhsab:' + df.sample_id
    # Exclude all copies when normalized duplicate labels disagree.
    conflict = df.groupby('dkey')['class'].nunique().gt(1)
    df.loc[df.dkey.isin(conflict[conflict].index), 'split'] = 'excluded'
    df.loc[df.dkey.duplicated() & df.dkey.ne(''), 'split'] = 'excluded'
    # Conservative: exclude external copies of any Phoenix text or parent context.
    keys = (set(phoenix.dkey) | set(phoenix.context_key)) - {''}
    df.loc[df.dkey.isin(keys), 'split'] = 'excluded'
    df['evaluation_eligible'] = False
    return df


def main():
    phoenix, gold = load_phoenix()
    lhsab = load_lhsab(phoenix)
    combined = pd.concat([phoenix, lhsab], ignore_index=True)
    assert combined.sample_id.is_unique
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, df in [('phoenix_processed', phoenix), ('lhsab_processed', lhsab), ('dataset_combined', combined), ('gold_combined', gold)]:
        df.to_csv(PROCESSED / (name + '.csv'), index=False, encoding='utf-8-sig')
    usable = combined[combined.split.eq('pool')]
    print('Rows by source and status:')
    print(pd.crosstab(combined.dataset_origin, combined.split))
    print('\nUsable labels:')
    print(pd.crosstab([usable.dataset_origin, usable.label_source], usable.label_binary))
    print('\nPhoenix evaluation rows:', int(combined.evaluation_eligible.sum()))
    print('Saved to', PROCESSED)


if __name__ == '__main__':
    main()
