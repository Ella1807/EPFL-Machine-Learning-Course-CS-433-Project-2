"""Fold-local probability ensembles; no transformer retraining required."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score

KEY = ['sample_id', 'fold']
MODELS = ['marbert_phoenix', 'hayaa_phoenix', 'marbert_combined', 'hayaa_combined']
THRESHOLDS = np.linspace(.05, .95, 37)
WEIGHTS = np.linspace(0, 1, 11)

def load_predictions(folder, split):
    merged = None
    for name in MODELS:
        model, source = name.split('_')
        path = folder / f'{model}_v1_binary_{source}_seeds1_mean_{split}.csv'
        if not path.exists():
            path = folder / f'{path.stem}(1).csv'
        d = pd.read_csv(path, dtype={'sample_id': str})
        if d.duplicated(KEY).any() or not d.y.isin([0,1]).all() or not d.p_1.between(0,1).all():
            raise ValueError(f'Invalid predictions: {path}')
        d = d[KEY + ['y', 'p_1', 'pred']].rename(columns={'p_1':name, 'pred':name+'_pred'})
        if merged is None:
            merged = d
        else:
            n = len(merged)
            merged = merged.merge(d, on=KEY+['y'], validate='one_to_one')
            if len(merged) != n or len(merged) != len(d):
                raise ValueError('Prediction sets or labels do not match')
    return merged

def score(y,pred,p):
    return dict(hate_f1=f1_score(y,pred,zero_division=0), precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0), macro_f1=f1_score(y,pred,average='macro',zero_division=0), average_precision=average_precision_score(y,p))

def threshold(y,p):
    return max(THRESHOLDS,key=lambda t:(f1_score(y,p>=t,zero_division=0),-abs(t-.5)))

def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p))

def run_method(method,v,t,cols):
    y=v.y.to_numpy(); a=v[cols].to_numpy(); b=t[cols].to_numpy(); info={}
    if method=='soft_fixed' or method=='soft_tuned':
        pv=a.mean(1); pt=b.mean(1)
    elif method=='weighted':
        w=max(WEIGHTS,key=lambda w:(f1_score(y,(a@np.array([w,1-w]))>=threshold(y,a@np.array([w,1-w])),zero_division=0),-abs(w-.5)))
        pv=a@np.array([w,1-w]); pt=b@np.array([w,1-w]); info['marbert_weight']=w
    elif method in ('type_aware','platform_aware'):
        field='text_type' if method=='type_aware' else 'platform'
        # Regularize subgroup weights toward equal voting; select using only fold validation.
        pv=a.mean(1); pt=b.mean(1)
        for g in v[field].unique():
            mask=v[field].eq(g).to_numpy(); mt=t[field].eq(g).to_numpy()
            if mask.sum()<10 or min(np.bincount(y[mask],minlength=2))<3: continue
            w=max(WEIGHTS,key=lambda w:(average_precision_score(y[mask],a[mask]@np.array([w,1-w]))-.1*(w-.5)**2,-abs(w-.5)))
            w=.5+(w-.5)*mask.sum()/(mask.sum()+20)
            pv[mask]=a[mask]@np.array([w,1-w]); pt[mt]=b[mt]@np.array([w,1-w]); info[str(g)]=w
    elif method=='calibrated':
        # Platt scaling of each model, using fold validation only.
        pv=[]; pt=[]
        for i in range(a.shape[1]):
            lr=LogisticRegression(C=.1).fit(logit(a[:,i:i+1]),y)
            pv.append(lr.predict_proba(logit(a[:,i:i+1]))[:,1]); pt.append(lr.predict_proba(logit(b[:,i:i+1]))[:,1])
        pv=np.mean(pv,axis=0); pt=np.mean(pt,axis=0)
    elif method=='stacking':
        lr=LogisticRegression(C=.1).fit(logit(a),y)
        pv=lr.predict_proba(logit(a))[:,1]; pt=lr.predict_proba(logit(b))[:,1]
        info['coefficients']=lr.coef_[0].tolist()
    else: raise ValueError(method)
    th=.5 if method=='soft_fixed' else threshold(y,pv)
    return pt,(pt>=th).astype(int),th,info

def main():
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(); ap.add_argument('--pred-dir',type=Path,default=root/'preds'/'combined'); ap.add_argument('--data',type=Path,default=root/'data'/'processed'/'dataset_combined.csv'); ap.add_argument('--output',type=Path,default=root/'results'/'combined'/'ensemble'); args=ap.parse_args()
    val=load_predictions(args.pred_dir,'val'); test=load_predictions(args.pred_dir,'test')
    meta=pd.read_csv(args.data,usecols=['sample_id','platform','text_type'],dtype={'sample_id':str})
    for d in (val,test):
        assert set(d.fold)==set(range(5))
    assert not test.sample_id.duplicated().any()
    val=val.merge(meta,on='sample_id',validate='many_to_one'); test=test.merge(meta,on='sample_id',validate='many_to_one')
    # was len(test)==336: the test set grows with each active-learning batch (random rows)
    print(f'test rows: {len(test)}, validation rows: {len(val)}')
    for fold in range(5):
        assert not set(val[val.fold==fold].sample_id)&set(test[test.fold==fold].sample_id)
    records=[]; predictions=[]; params=[]
    for name in MODELS:
        records.append(dict(source=name.split('_')[1],method=name.split('_')[0],**score(test.y,test[name+'_pred'],test[name])))
    for source,cols in [('phoenix',MODELS[:2]),('combined',MODELS[2:]),('all_four',MODELS)]:
        methods=['soft_fixed','soft_tuned','calibrated','stacking']
        if len(cols)==2: methods+=['weighted','type_aware','platform_aware']
        for method in methods:
            pieces=[]
            for fold in range(5):
                v=val[val.fold==fold]; t=test[test.fold==fold]; p,pred,th,info=run_method(method,v,t,cols)
                pieces.append(t[KEY+['y']].assign(prob=p,pred=pred,threshold=th,source=source,method=method))
                params.append(dict(source=source,method=method,fold=fold,threshold=th,parameters=str(info)))
            d=pd.concat(pieces); predictions.append(d); records.append(dict(source=source,method=method,**score(d.y,d.pred,d.prob)))
    results=pd.DataFrame(records); args.output.mkdir(parents=True,exist_ok=True)
    results.to_csv(args.output/'comparison.csv',index=False); pd.concat(predictions).to_csv(args.output/'predictions.csv',index=False); pd.DataFrame(params).to_csv(args.output/'parameters.csv',index=False)
    print(results.round(4).to_string(index=False))
if __name__=='__main__': main()
