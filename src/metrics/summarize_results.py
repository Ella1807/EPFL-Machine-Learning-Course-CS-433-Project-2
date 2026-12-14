"""Summarize existing HateWatch experiments; no model loading or training.

Run from the repository root: python -m src.metrics.summarize_results
Use --include-untagged only for older, verified hierarchy/hybrid runs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.utils.common import RESULTS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["hate_f1", "hate_precision", "hate_recall", "false_alarm_rate",
           "miss_rate", "binary_macro_f1", "macro_f1_3class", "offensive_f1",
           "average_precision", "false_alarm_normal", "false_alarm_offensive"]
ALIASES = {"precision": "hate_precision", "recall": "hate_recall",
           "false_positive_rate": "false_alarm_rate",
           "false_negative_rate": "miss_rate", "macro_f1": "binary_macro_f1"}
MODELS = {"hayaa": "HAYAA", "marbert": "MARBERTv2", "ensemble": "Ensemble"}
STRATEGIES = ["binary", "flat", "hate_first", "normal_first"]


def normalize(df):
    return df.rename(columns={k: v for k, v in ALIASES.items() if v not in df})


def extract(path, root, tag, include_untagged):
    rel = path.relative_to(root).as_posix()
    lower = rel.lower()
    if any(x in lower for x in ("pilot", "gpu_test", "debug", "new_annotations", "reannotat")):
        return None
    df = normalize(pd.read_csv(path))
    cols = set(df)
    if not ("hate_f1" in cols or "hate_f1_mean" in cols):
        return None
    if {"model", "objective"} <= cols:
        section = "threshold"
        df["method"] = df["objective"]
    elif {"source", "method"} <= cols:
        section = "source_ensemble"
        df["model"] = df["method"].where(df["method"].isin(MODELS), "ensemble")
    elif "method" in cols:
        section = "hybrid" if any(df.method.astype(str).str.contains(
            r"equal_weight|hayaa_|marbert_", regex=True)) else "classification"
        if section == "classification":
            model = next((m for m in ("hayaa", "marbert") if m in lower), None)
            if not model or not set(df.method).intersection(STRATEGIES):
                return None
            df["model"] = model
        else:
            df["model"] = df.method.map(lambda m: next(
                (x for x in ("hayaa", "marbert") if str(m).startswith(x+"_")), "ensemble"))
    else:
        return None
    if section != "source_ensemble" and tag.lower() not in lower and not include_untagged:
        return None
    config = path.parent / "config.json"
    cfg = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    pf = path.parent / "per_fold.csv"
    if pf.exists() and section != "source_ensemble":
        folds = pd.read_csv(pf)
        if "fold" in folds and folds.fold.nunique() != 5:
            print("Skipping incomplete run:", rel)
            return None
    elif section == "classification" and ("n" in df and df.n.max() < 300):
        return None
    if section == "source_ensemble" and "n" in df and df.n.max() < 300:
        return None
    df["section"] = section
    df["run"] = str(path.parent.relative_to(root))
    df["file"] = rel
    df["training_source"] = df["source"] if "source" in df else cfg.get(
        "train_source", "combined" if "combined" in lower or section == "threshold" else "unknown")
    df["config_json"] = json.dumps(cfg, sort_keys=True)
    rows = []
    for basis in ("fold_mean", "pooled"):
        suffix = "_mean" if basis == "fold_mean" else ""
        if "hate_f1"+suffix not in df:
            continue
        out = df[["section", "run", "file", "model", "method",
                  "training_source", "config_json"]].copy()
        out["aggregation"] = basis
        for m in METRICS:
            out[m] = df.get(m+suffix, np.nan)
            out[m+"_std"] = df.get(m+"_std", np.nan) if suffix else np.nan
        for m in ("threshold_mean", "threshold_std", "n", "fp", "fn", "tp", "tn"):
            out[m] = df.get(m, np.nan)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def savefig(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / (name+"."+ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def bars(df, out, name, group, category, order=None):
    if df.empty:
        return
    # Never average independent runs or mix aggregation conventions.
    df = df.copy()
    if df.duplicated([group, category]).any():
        df[group] = df[group].astype(str)+" / "+df.run.astype(str)
    if df.duplicated([group, category]).any():
        print("Ambiguous rows; skipping figure:", name)
        return
    cats = order or list(dict.fromkeys(df[category]))
    groups = list(dict.fromkeys(df[group]))
    fig, ax = plt.subplots(figsize=(max(6, len(cats)*1.1), 4))
    x = np.arange(len(cats))
    w = .8/len(groups)
    for i, g in enumerate(groups):
        d = df[df[group] == g].set_index(category).reindex(cats)
        err = d.hate_f1_std.to_numpy(float)
        ax.bar(x+(i-(len(groups)-1)/2)*w, d.hate_f1, w,
               yerr=err if np.isfinite(err).any() else None, capsize=3,
               label=MODELS.get(g, str(g)))
    ax.set_xticks(x, [str(c).replace("_", " ") for c in cats], rotation=25, ha="right")
    ax.set_ylabel("Hate F1-score")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    ax.set_title("Mean across folds" if df.aggregation.iloc[0]=="fold_mean" else "Pooled out-of-fold predictions")
    savefig(fig, out, name)


def tradeoff(df, out):
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for (model, run), d in df.groupby(["model", "run"]):
        ax.scatter(d.false_alarm_rate, d.miss_rate, label=MODELS.get(model, model)
                   + (" / "+run if df.run.nunique()>1 else ""))
        for (far, mr), points in d.groupby(["false_alarm_rate", "miss_rate"]):
            ax.annotate(", ".join(points.method), (far,mr), xytext=(5,5),
                        textcoords="offset points", fontsize=7)
    ax.set(xlabel="False alarm rate", ylabel="Miss rate", xlim=(0,None), ylim=(0,None))
    ax.grid(alpha=.2)
    ax.legend()
    savefig(fig,out,"threshold_tradeoff")


def confusion(root, df, out):
    records = []
    for run in df.run.unique():
        path = root / run / "predictions.csv"
        if not path.exists():
            continue
        p = pd.read_csv(path)
        if not {"model","objective","sample_id","y","pred"} <= set(p):
            continue
        for (model, obj), d in p.groupby(["model","objective"]):
            if d.sample_id.duplicated().any() or not set(d.y)<= {0,1,2} or not set(d.pred)<= {0,1}:
                print("Skipping incompatible predictions:", path, model,obj)
                continue
            tab = pd.crosstab(d.y, d.pred).reindex(index=[0,1,2],columns=[0,1],fill_value=0)
            records.append(dict(run=run, model=model, objective=obj, n=len(d),
                                tn=int(tab.loc[[0,1],0].sum()), fp=int(tab.loc[[0,1],1].sum()),
                                fn=int(tab.loc[2,0]), tp=int(tab.loc[2,1]),
                                normal_fp=int(tab.loc[0,1]), offensive_fp=int(tab.loc[1,1])))
            if (model,obj) not in [("hayaa","cost_1.25"),("ensemble","cost_1.25"),
                                   ("ensemble","cost_1.5"),("marbert","fixed")]:
                continue
            fig, ax = plt.subplots(figsize=(4.3,3.3))
            ax.imshow(tab, cmap="Blues")
            for i in range(3):
                for j in range(2):
                    v=tab.iloc[i,j]
                    ax.text(j,i,str(v),ha="center",va="center",
                            color="white" if v>tab.to_numpy().max()/2 else "black")
            ax.set(xticks=[0,1],xticklabels=["Non-hate","Hate"],yticks=[0,1,2],
                   yticklabels=["Normal","Offensive","Hate"],xlabel="Predicted",ylabel="True",
                   title=MODELS.get(model,model)+" / "+obj)
            run_name = run.replace("/", "_").replace("\\", "_")
            savefig(fig, out, "confusion_" + run_name + "_" + model + "_" + obj)
    return pd.DataFrame(records)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir",type=Path,default=RESULTS)
    ap.add_argument("--tag",default="final_v1")
    ap.add_argument("--include-untagged",action="store_true")
    a=ap.parse_args()
    root=a.results_dir.resolve()
    out=root/"summary"
    figures=out/"figures"
    tables=out/"tables"
    figures.mkdir(parents=True,exist_ok=True)
    tables.mkdir(parents=True,exist_ok=True)
    frames=[]
    for path in sorted(root.rglob("*.csv")):
        if out in path.parents or path.name not in ("comparison.csv","metrics.csv"):
            continue
        # Older evaluation metrics contain all fields in comparison.csv plus errors.
        if path.name=="comparison.csv" and (path.parent/"metrics.csv").exists():
            header=pd.read_csv(path.parent/"metrics.csv",nrows=0).columns
            if {"source","method","hate_f1"}<=set(header):
                continue
        frame=extract(path,root,a.tag,a.include_untagged)
        if frame is not None:
            frames.append(frame)
            print("Included:",path.relative_to(root))
    if not frames:
        raise SystemExit("No compatible final results found. Check --results-dir and --tag.")
    all_df=pd.concat(frames,ignore_index=True)
    all_df.to_csv(out/"all_results.csv",index=False)
    source=all_df[all_df.section=="source_ensemble"]
    data=source[source.method.isin(["hayaa","marbert"]) & source.training_source.isin(["phoenix","combined"])]
    ens=source[~source.method.isin(["hayaa","marbert"])]
    cls=all_df[all_df.section=="classification"]
    hybrid=all_df[all_df.section=="hybrid"]
    if cls.empty and not hybrid.empty:
        cls=hybrid[hybrid.method.str.match(r"^(hayaa|marbert)_(binary|flat|hate_first|normal_first)$")].copy()
        cls["method"]=cls.method.str.replace(r"^(hayaa|marbert)_","",regex=True)
    threshold=all_df[all_df.section=="threshold"]
    for name,d in [("data_comparison",data),("classification_comparison",cls),
                   ("ensemble_comparison",ens),("hybrid_comparison",hybrid),("threshold_comparison",threshold)]:
        d.to_csv(out/(name+".csv"),index=False)
        if d.empty:
            print("Missing section:",name)
    for basis in ("pooled","fold_mean"):
        for name,d,g,c,order in [
            ("data_selection",data,"model","training_source",["phoenix","combined"]),
            ("classification_strategies",cls,"model","method",STRATEGIES),
            ("ensemble_comparison",ens,"training_source","method",None),
            ("hybrid_comparison",hybrid,"model","method",None)]:
            bars(d[d.aggregation==basis],figures,name+"_"+basis,g,c,order)
    t=threshold[threshold.aggregation=="fold_mean"]
    tradeoff(t,figures)
    counts=confusion(root,t,figures)
    counts.to_csv(out/"threshold_confusion_counts.csv",index=False)
    # Ranking is conditional on the latest threshold benchmark, not across protocols.
    rank=t.copy()
    rank["cost_1.25"]=1.25*rank.false_alarm_rate+rank.miss_rate
    rank=rank.sort_values(["cost_1.25","hate_f1"],ascending=[True,False])
    rank.to_csv(out/"model_ranking.csv",index=False)
    for name,d in [("main_results",all_df),("threshold_results",t)]:
        columns=["run","aggregation","training_source","model","method","hate_f1",
                 "hate_f1_std","false_alarm_rate","miss_rate","macro_f1_3class"]
        try:
            d[columns].to_latex(tables/(name+".tex"),index=False,escape=True,
                                 float_format="%.3f",na_rep="--")
        except ImportError:
            # Pandas 2.x requires optional Jinja2; keep the script standalone.
            def fmt(v):
                if pd.isna(v):
                    return "--"
                if isinstance(v, (float, np.floating)):
                    return f"{v:.3f}"
                return str(v).replace("_", chr(92)+"_")
            br = chr(92)
            lines = [br+"begin{tabular}{"+"l"*len(columns)+"}", br+"hline",
                     " & ".join(map(fmt,columns))+" "+br*2, br+"hline"]
            lines += [" & ".join(map(fmt,row))+" "+br*2
                      for row in d[columns].itertuples(index=False,name=None)]
            lines += [br+"hline",br+"end{tabular}"]
            (tables/(name+".tex")).write_text(chr(10).join(lines),encoding="utf-8")
    print("\nSummary saved to:",out)
    if not rank.empty:
        print(rank[["model","method","hate_f1","false_alarm_rate","miss_rate","cost_1.25"]].to_string(index=False))

if __name__=="__main__":
    main()
