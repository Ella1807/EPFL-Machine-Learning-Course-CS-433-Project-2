"""Exploratory hybrid and equal-weight ensemble evaluation on saved test predictions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'results' / 'hierarchy')
    a = ap.parse_args()
    keys = ['fold', 'sample_id', 'y']
    frames = {}
    for model in ['marbert', 'hayaa']:
        d = pd.read_csv(a.root / f'{model}_combined_text_final_v1_seeds1' / 'predictions.csv')
        for method, g in d.groupby('method'):
            frames[model, method] = g.set_index(keys).sort_index()
    ref = frames['marbert', 'hate_first'].index
    assert ref.is_unique and set(ref.get_level_values('fold')) == set(range(5))
    assert all(g.index.equals(ref) for g in frames.values()), 'Prediction splits differ'
    rows = []
    def add(name, p, pred, binary=False):
        d = ref.to_frame(index=False)
        d['method'] = name
        d['p_hate'] = p
        d['pred'] = pred
        d['binary'] = binary
        rows.append(d)
    for (model, method), g in frames.items():
        add(f'{model}_{method}', g.p_hate.to_numpy(), g.pred.to_numpy(), method == 'binary')
    for first, second in [('hayaa','marbert'), ('marbert','hayaa')]:
        h = frames[first,'hate_first'].p_hate.to_numpy()
        g = frames[second,'hate_first']
        den = g.p_normal.to_numpy() + g.p_offensive.to_numpy()
        if np.any(den <= 0):
            raise ValueError('Conditional probabilities unavailable due to saturation')
        o = g.p_offensive.to_numpy() / den
        add(f'{first}_hate_{second}_nonhate', h, np.where(h >= .5, 2, (o >= .5).astype(int)))
    h = (frames['hayaa','binary'].p_hate.to_numpy() + frames['marbert','binary'].p_hate.to_numpy()) / 2
    add('equal_weight_binary', h, (h >= .5).astype(int), True)
    allp = pd.concat(rows, ignore_index=True)
    stats = []
    for (method, fold), d in allp.groupby(['method','fold']):
        y = d.y.to_numpy(); pred = d.pred.to_numpy(); yh = y == 2; ph = pred == (1 if d.binary.iloc[0] else 2)
        r = dict(method=method, fold=fold, hate_f1=f1_score(yh,ph,zero_division=0), hate_precision=precision_score(yh,ph,zero_division=0), hate_recall=recall_score(yh,ph,zero_division=0), false_alarm_rate=ph[~yh].mean(), miss_rate=(~ph[yh]).mean(), average_precision=average_precision_score(yh,d.p_hate), binary_macro_f1=f1_score(yh,ph,average='macro',zero_division=0))
        if not d.binary.iloc[0]:
            r['macro_f1_3class']=f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)
            r['offensive_f1']=f1_score(y==1,pred==1,zero_division=0)
        stats.append(r)
    per = pd.DataFrame(stats)
    summary = per.drop(columns='fold').groupby('method').agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    out = a.root / 'hybrid_exploratory'; out.mkdir(parents=True,exist_ok=True)
    allp.to_csv(out/'predictions.csv',index=False); per.to_csv(out/'per_fold.csv',index=False); summary.to_csv(out/'comparison.csv')
    print(summary[['hate_f1_mean','hate_f1_std','false_alarm_rate_mean','miss_rate_mean','macro_f1_3class_mean']].round(4).to_string())
    print('Results:',out)

if __name__ == '__main__':
    main()
