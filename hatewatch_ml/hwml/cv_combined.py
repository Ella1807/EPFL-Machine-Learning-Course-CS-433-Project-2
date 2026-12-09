"""Grouped CV on Phoenix, with optional L-HSAB training-only data.
Run: python -m hwml.cv_combined --train-source combined
"""
from pathlib import Path
import argparse
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .balance_data import balance_training_set

PROCESSED = Path(__file__).resolve().parents[1] / 'data' / 'processed'
SEED = 42
K = 5
TRAIN_SOURCES = ('phoenix', 'lhsab', 'combined', 'combined_full')


def load_dataset():
    return pd.read_csv(PROCESSED / 'dataset_combined.csv', dtype={'sample_id': str}, encoding='utf-8-sig')


def labelled_pool(df, scheme='binary'):
    if scheme not in ('binary', '3class'):
        raise ValueError('Unknown label scheme')
    pool = df.loc[df.split.eq('pool') & df[f'label_{scheme}'].notna()].copy()
    pool['y'] = pool[f'label_{scheme}'].astype(int)
    if not pool.sample_id.is_unique or pool.group.isna().any() or pool.dkey.isna().any():
        raise ValueError('Missing groups/keys or duplicate IDs')
    return pool


def test_rows(df, scheme='binary'):
    pool = labelled_pool(df, scheme)
    eligible = pool.evaluation_eligible.astype(str).str.lower().isin(['true', '1'])
    return pool.loc[pool.dataset_origin.eq('phoenix') & pool.label_source.eq('human') & eligible].copy()


def without_overlap(pool, held):
    # Also block parent text appearing as an input in another partition.
    keys = set(held.dkey.dropna()) | set(held.context_key.dropna())
    keys.discard('')
    return pool.loc[~pool.group.isin(held.group) & ~pool.dkey.isin(keys) & ~pool.context_key.isin(keys)].copy()


def up_to_batch(df, max_batch):
    """Learning curve: keep Phoenix rows labelled in batches <= max_batch (L-HSAB always kept)."""
    if max_batch is None or 'batch' not in df:
        return df
    return df.loc[df.dataset_origin.ne('phoenix') | df.batch.le(max_batch)].copy()


def folds(df, scheme='binary', train_source='combined', k=K, seed=SEED, max_batch=None):
    """Yield (fold, train, validation, test), with balancing AFTER both splits.
    max_batch limits training/validation rows to active-learning batches <= max_batch; the test
    folds stay identical, so points on the learning curve are comparable."""
    if train_source not in TRAIN_SOURCES:
        raise ValueError(f'Unknown source: {train_source}')
    pool = labelled_pool(df, scheme)
    gold = test_rows(df, scheme).sort_values('sample_id').reset_index(drop=True)
    outer = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, ti) in enumerate(outer.split(gold, gold.label_binary, groups=gold.group)):
        te = gold.iloc[ti].copy()
        remaining = up_to_batch(without_overlap(pool, te), max_batch)
        candidates = gold[gold.sample_id.isin(remaining.sample_id)]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed+i)
        _, vi = next(inner.split(candidates, candidates.label_binary, groups=candidates.group))
        va = candidates.iloc[vi].copy()
        if va.label_binary.nunique() != 2 or te.label_binary.nunique() != 2:
            raise ValueError(f'Fold {i}: missing binary class in evaluation')
        tr = without_overlap(remaining, va)
        if train_source in ('phoenix', 'lhsab'):
            tr = tr.loc[tr.dataset_origin.eq(train_source)].copy()
        elif train_source == 'combined':
            tr = balance_training_set(tr, seed=seed+i)
        for a,b in [(tr,va),(tr,te),(va,te)]:
            assert not set(a.sample_id)&set(b.sample_id)
            assert not set(a.group)&set(b.group)
            assert not set(a.dkey)&set(b.dkey)
        assert tr.y.nunique() == (2 if scheme == 'binary' else 3)
        yield i,tr,va,te


def describe(df, scheme='binary', train_source='combined'):
    seen = []
    for i,tr,va,te in folds(df, scheme, train_source):
        seen.extend(te.sample_id)
        print(f'Fold {i}: train={len(tr)} validation={len(va)} test={len(te)}')
        print(pd.crosstab(tr.dataset_origin, tr.label_3class).rename(columns={0:'normal',1:'offensive',2:'hate'}))
        print('Validation hate:', int(va.label_binary.sum()), '| Test hate:', int(te.label_binary.sum()))
    assert len(seen)==len(set(seen))==len(test_rows(df, scheme))
    print(f'OK: {len(seen)} unique Phoenix test samples; no shared IDs, groups or duplicate text keys.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scheme', choices=('binary','3class'), default='binary')
    parser.add_argument('--train-source', choices=TRAIN_SOURCES, default='combined')
    args = parser.parse_args()
    describe(load_dataset(), args.scheme, args.train_source)
