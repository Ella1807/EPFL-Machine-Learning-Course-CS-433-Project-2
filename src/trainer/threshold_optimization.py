"""Binary threshold selection on validation only; evaluate once per held-out fold."""
import argparse
import gc
import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from transformers import AutoTokenizer, TrainingArguments, DataCollatorWithPadding, EarlyStoppingCallback, set_seed
from src.utils.common import ROOT, load_classifier, model_input
from src.datasets.cv_combined import load_dataset, folds
from src.model.registry import INITS
from src.datasets.encoded import Enc
from src.trainer.weighted import WeightedTrainer
from src.metrics.classification import softmax, macro_f1

def train(tr, va, te, model_name, fold, a, out):
    hf = INITS[model_name]
    tok = AutoTokenizer.from_pretrained(hf)
    def encode(df):
        t, c = model_input(df, False)
        return Enc(tok, t, c, (df.y.to_numpy() == 2).astype(int), a.max_len)
    dt, dv, de = map(encode, (tr, va, te))
    y = (tr.y.to_numpy() == 2).astype(int)
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError("Missing training class")
    weights = torch.tensor(len(y)/(2*counts), dtype=torch.float)
    set_seed(a.seed)
    model = load_classifier(hf, num_labels=2, ignore_mismatched_sizes=True,
                            id2label={0:"not_hate",1:"hate"},
                            label2id={"not_hate":0,"hate":1})
    ck = out / "checkpoints" / f"{model_name}_{fold}"
    args = TrainingArguments(
        output_dir=str(ck), learning_rate=a.lr, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=8,
        gradient_accumulation_steps=16//a.batch,
        # = warmup_ratio=0.1 as computed by transformers 4.57 (newer versions dropped warmup_ratio)
        warmup_steps=math.ceil(0.1*a.epochs*max(math.ceil(len(dt)/a.batch)//(16//a.batch),1)),
        weight_decay=.01, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True,
        report_to=[], seed=a.seed, fp16=torch.cuda.is_available(),
        disable_tqdm=False)
    trainer = WeightedTrainer(model=model,args=args,train_dataset=dt,eval_dataset=dv,
        processing_class=tok,compute_metrics=macro_f1,class_weights=weights,
        data_collator=DataCollatorWithPadding(tok),callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    print(f"{model_name} fold {fold} | Trainer: {trainer.args.device} | Model: {next(model.parameters()).device}",flush=True)
    if a.require_xpu and (trainer.args.device.type != "xpu" or next(model.parameters()).device.type != "xpu"):
        raise RuntimeError("Requested XPU but training is not on XPU")
    trainer.train()
    pv = softmax(trainer.predict(dv).predictions)[:,1]
    pt = softmax(trainer.predict(de).predictions)[:,1]
    del trainer, model
    shutil.rmtree(ck, ignore_errors=True)  # only the probabilities are kept; checkpoints are ~1-2 GB each
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    elif hasattr(torch,"xpu") and torch.xpu.is_available(): torch.xpu.empty_cache()
    return pv, pt

def rates(y, p, t):
    q = p >= t
    if not y.any() or y.all(): raise ValueError("Both classes required")
    return float(q[~y].mean()), float((~q[y]).mean())

def select(y, p, objective):
    # Fixed, predeclared grid; deterministic ties favor threshold nearest 0.5.
    grid = np.linspace(0,1,101)
    def loss(t):
        far, miss = rates(y,p,t)
        if objective == "f1": return -f1_score(y,p>=t,zero_division=0)
        if objective == "balanced": return (far+miss)/2
        if objective == "cost_1.25": return (1.25*far+miss)/2.25
        if objective == "cost_1.5": return (1.5*far+miss)/2.5
        if objective == "cost_2": return (2*far+miss)/3
        raise ValueError(objective)
    return float(min(grid,key=lambda t:(round(loss(t),12),round(abs(t-.5),12),-t)))

def evaluate(y,p,t):
    q=p>=t
    far,miss=rates(y,p,t)
    return dict(hate_f1=f1_score(y,q,zero_division=0),
        hate_precision=precision_score(y,q,zero_division=0),
        hate_recall=recall_score(y,q,zero_division=0),
        binary_macro_f1=f1_score(y,q,average="macro",zero_division=0),
        false_alarm_rate=far,miss_rate=miss,average_precision=average_precision_score(y,p),
        fp=int((~y&q).sum()),fn=int((y&~q).sum()))

def parse_args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds",type=int,nargs="+",choices=range(5),default=list(range(5)))
    ap.add_argument("--seed",type=int,default=1)
    ap.add_argument("--batch",type=int,choices=[1,2,4,8,16],default=4)
    ap.add_argument("--epochs",type=int,default=6)
    ap.add_argument("--lr",type=float,default=2e-5)
    ap.add_argument("--max-len",type=int,default=128)
    ap.add_argument("--tag",default="final_v1")
    ap.add_argument("--require-xpu",action="store_true")
    ap.add_argument("--max-batch",type=int,help="use active-learning batches <= k (test = original 400 + all "
                    "random AL rows). Omit to reproduce final_v1 (original 400 only)")
    return ap.parse_args()

def run(a):
    out=ROOT/"results"/"thresholds"/a.tag
    out.mkdir(parents=True,exist_ok=True)
    config=dict({k:v for k,v in vars(a).items() if not (k=="max_batch" and v is None)},torch_version=torch.__version__,transformers_version=transformers.__version__,
                train_source="combined",effective_batch=16,warmup_ratio=.1,context=False)
    cfg=out/"config.json"
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise ValueError("Different configuration already exists; choose a new tag.")
    cfg.write_text(json.dumps(config,indent=2))
    ds=load_dataset()
    if a.max_batch is None and "batch" in ds: ds=ds[ds.dataset_origin.ne("phoenix") | ds.batch.eq(0)].copy()
    summaries=[]; predictions=[]; raw=[]; split_rows=[]
    for f,tr,va,te in folds(ds,"3class","combined",max_batch=a.max_batch):
        if f not in a.folds: continue
        for part,df in [("train",tr),("val",va),("test",te)]:
            split_rows.append(df[["sample_id","y"]].assign(fold=f,split=part))
        probs={}
        for m in ("marbert","hayaa"):
            cache=out/f"raw_{m}_fold{f}.csv"
            if cache.exists():
                d=pd.read_csv(cache,dtype={"sample_id":str})
                arr=[]
                for part,df in [("val",va),("test",te)]:
                    g=d[d.split==part]
                    if list(g.sample_id)!=list(df.sample_id.astype(str)) or list(g.y)!=list(df.y):
                        raise ValueError("Cached split mismatch")
                    arr.append(g.p_hate.to_numpy())
                pv,pt=arr
            else:
                pv,pt=train(tr,va,te,m,f,a,out)
                d=pd.concat([va[["sample_id","y"]].assign(split="val",p_hate=pv),
                             te[["sample_id","y"]].assign(split="test",p_hate=pt)])
                d=d.assign(fold=f,model=m)
                tmp=cache.with_suffix(".tmp"); d.to_csv(tmp,index=False); tmp.replace(cache)
            raw.append(d)
            probs[m]=(pv,pt)
        probs["ensemble"]=tuple((x+y)/2 for x,y in zip(probs["marbert"],probs["hayaa"]))
        yv=va.y.to_numpy()==2; yt=te.y.to_numpy()==2
        for name,(pv,pt) in probs.items():
            for obj in ("fixed","f1","balanced","cost_1.25","cost_1.5","cost_2"):
                t=.5 if obj=="fixed" else select(yv,pv,obj)
                summaries.append(dict(model=name,objective=obj,fold=f,threshold=t,
                    **evaluate(yt,pt,t)))
                predictions.append(te[["sample_id","y"]].assign(fold=f,model=name,objective=obj,
                    threshold=t,p_hate=pt,pred=(pt>=t).astype(int)))
        per=pd.DataFrame(summaries)
        stats=per.drop(columns="fold").groupby(["model","objective"]).agg(["mean","std"])
        stats.columns=["_".join(c) for c in stats.columns]
        per.to_csv(out/"per_fold.csv",index=False)
        stats.to_csv(out/"comparison.csv")
        pd.concat(predictions).to_csv(out/"predictions.csv",index=False)
        pd.concat(raw).to_csv(out/"validation_and_test_probabilities.csv",index=False)
        pd.concat(split_rows).to_csv(out/"splits.csv",index=False)
        print(stats[["hate_f1_mean","false_alarm_rate_mean","miss_rate_mean","threshold_mean"]].round(4),flush=True)
    print("Results:",out)

if __name__=="__main__":
    run(parse_args())
