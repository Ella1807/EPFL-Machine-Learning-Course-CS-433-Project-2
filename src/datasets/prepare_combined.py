"""Prepare Phoenix + L-HSAB without overwriting the original experiment files.
Run from the repository root: python -m src.datasets.prepare_combined

Active learning (optional, used when the files exist):
  data/raw/phoenix_pool.csv                     new Phoenix extraction, unlabelled
        columns: sample_id, platform, text_type, searched_group, text, context_post [, ai_5class]
  annotation/active/al_batch<k>_selection.csv   written by src.datasets.select_batch (which rows, why)
  annotation/active/al_batch<k>_filled.xlsx     the same batch, labelled by the annotator

New columns:
  batch      0 = the original enriched 400, k = active-learning batch k, NaN = not labelled / L-HSAB
  selection  original | random | uncertain | disagreement
  split      pool | excluded | unlabelled (pool rows nobody has labelled yet)
Only `original` and `random` rows are evaluation_eligible: rows picked BECAUSE the model was
unsure are deliberately hard, so they are used for training only, never for testing.
"""
import re
from hashlib import sha256

import pandas as pd
import numpy as np

from src.utils.common import DATA, PROCESSED, ANNOTATION, clean_text, dedupe_key, five_to, human_label
from src.datasets.merge_gold import read_sheet

RAW = DATA / 'raw'
POOL_FILE = RAW / 'phoenix_pool.csv'
ACTIVE = ANNOTATION / 'active'
POOL_COLS = ['sample_id', 'platform', 'text_type', 'searched_group', 'text', 'context_post']


def thread_groups(df):
    """A post and its comments share a group (approximated from the parent text)."""
    parent = df.context_key.where(df.text_type.eq('comment'), df.dkey)
    return ['phoenix:' + sha256(k.encode()).hexdigest() if k else 'row:' + sid
            for k, sid in zip(parent, df.sample_id)]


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
    df['group'] = thread_groups(df)
    # Same policy as the existing code: first normalized duplicate survives.
    df.loc[df.dkey.duplicated() & df.dkey.ne(''), 'split'] = 'excluded'
    df.loc[df.label_binary.isna(), 'split'] = 'excluded'
    df['evaluation_eligible'] = df.label_source.eq('human') & df.split.eq('pool')
    df['batch'] = 0
    df['selection'] = 'original'
    return df, gold


def load_active_labels():
    """Selection files and filled sheets of every active-learning batch."""
    selections, golds = [], []
    for path in sorted(ACTIVE.glob('al_batch*_selection.csv')):
        k = int(re.search(r'batch(\d+)', path.stem).group(1))
        s = pd.read_csv(path, dtype={'sample_id': str})[['sample_id', 'selection']]
        s['batch'] = k
        selections.append(s)
        filled = ACTIVE / f'al_batch{k}_filled.xlsx'
        if filled.exists():
            g = read_sheet(filled)
            g = g[g.sample_id.isin(s.sample_id)].copy()
            g['batch'] = k
            golds.append(g)
            print(f'batch {k}: {len(s)} selected, {len(g)} labelled')
        else:
            print(f'batch {k}: {len(s)} selected, not labelled yet ({filled.name} missing)')
    sel = pd.concat(selections, ignore_index=True) if selections else pd.DataFrame(
        columns=['sample_id', 'selection', 'batch'])
    gold = pd.concat(golds, ignore_index=True) if golds else pd.DataFrame(
        columns=['sample_id', 'class', 'target', 'incitement', 'notes'])
    if sel.sample_id.duplicated().any():
        raise SystemExit('a sample_id was selected in two batches')
    gold['label_binary'] = gold['class'].map(lambda v: human_label(v, 'binary'))
    gold['label_3class'] = gold['class'].map(lambda v: human_label(v, '3class'))
    gold.loc[gold['class'].astype(str).str.lower().ne('hate'), 'incitement'] = np.nan
    gold['annotator'] = 'Marlene'
    return sel, gold


def load_pool(phoenix):
    """New Phoenix extraction: labelled rows from active-learning batches, the rest 'unlabelled'."""
    if not POOL_FILE.exists():
        return None, None
    df = pd.read_csv(POOL_FILE, dtype={'sample_id': str}, encoding='utf-8-sig')
    missing = set(POOL_COLS) - set(df.columns)
    if missing:
        raise SystemExit(f'{POOL_FILE.name} lacks columns {sorted(missing)}')
    if not df.sample_id.is_unique or df.sample_id.isin(phoenix.sample_id).any():
        raise SystemExit(f'{POOL_FILE.name}: duplicate sample_ids, or ids already used by the 400')
    if 'ai_5class' not in df:
        df['ai_5class'] = pd.NA
    df = df[POOL_COLS + ['ai_5class']].copy()
    df['ai_5class'] = df.ai_5class.astype('string').str.strip().str.lower()
    for scheme in ('binary', '3class'):
        df['ai_' + scheme] = df.ai_5class.map(lambda v: five_to(v, scheme))
    df['dataset_origin'] = 'phoenix'
    df['source'] = 'pool'
    df['ai_source'] = 'pool (AI)'

    sel, gold = load_active_labels()
    df = df.merge(sel, on='sample_id', how='left')
    df = df.merge(gold[['sample_id', 'class', 'label_binary', 'label_3class']], on='sample_id', how='left')
    is_h = df.sample_id.isin(gold.sample_id)
    df['label_source'] = np.where(is_h, 'human', 'none')
    df['label_original'] = df['class']
    df = preprocess(df)
    df['group'] = thread_groups(df)
    # drop copies of the original 400 and internal duplicates
    known = set(phoenix.dkey) - {''}
    df.loc[df.dkey.isin(known) | (df.dkey.duplicated() & df.dkey.ne('')), 'split'] = 'excluded'
    df.loc[is_h & df.label_binary.isna(), 'split'] = 'excluded'           # unsure / not usable
    df.loc[~is_h & df.split.eq('pool'), 'split'] = 'unlabelled'
    df['evaluation_eligible'] = is_h & df.split.eq('pool') & df.selection.eq('random')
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
    pool, pool_gold = load_pool(phoenix)
    if pool is not None:
        phoenix = pd.concat([phoenix, pool], ignore_index=True)
        gold = pd.concat([gold, pool_gold], ignore_index=True)
        print('\nNew pool by status and selection:')
        print(pd.crosstab(pool.split, pool.selection.fillna('-')))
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
