"""Fit a new evidence hybrid. Run from the project root; existing runs are read-only."""
import argparse, csv, gc, json, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
import joblib

def cutoff(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
    return float(t[np.argmax(f)])  # predict unsupported at or above this score

def metrics(y,flags):
    y=np.asarray(y,bool); flags=np.asarray(flags,bool)
    tp=int(sum(y&flags));fp=int(sum(~y&flags));fn=int(sum(y&~flags))
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))
def gather_lect(split,rows,args,L,torch):
    from transformers import AutoTokenizer,AutoConfig,AutoModelForTokenClassification
    from peft import PeftModel
    root=Path("results"); sub=root/"lettuce_summary_lora_v1"
    lookup={str(c["claim_id"]):c for c in rows}
    assert len(lookup)==len(rows)
    scores={k:{} for k in lookup}
    names=["frozen","adapter"]
    for name,path in zip(names,([root/"lettucedetect_base_v1_test_predictions.csv",sub/"exploratory_adapter_full_test.csv"] if split=="test" else [sub/"validation_frozen.csv",sub/"validation_adapter.csv"])):
        if split=="train" or not path.is_file():continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                k=r["claim_id"]
                if k not in lookup or name in scores[k]:raise ValueError(f"Unexpected/duplicate ID in {path}: {k}")
                gold=r.get("true_label") if "true_label" in r else {"True":"unsupported","False":"supported"}[r["is_unsupported"]]
                if gold!=lookup[k]["true_label"]:raise ValueError(f"Gold mismatch: {k}")
                scores[k][name]=float(r["max_unsupported_token_score"])
    needed={k for k,v in scores.items() if len(v)<2}
    if needed:
        groups={}
        for r in L.records(Path("data/processed")/(split+"_claims.jsonl")):
            k=str(r["claim_id"])
            if k not in needed:continue
            rid=str(r["response_id"]);g=groups.setdefault(rid,[r["prompt"],str(r["source_id"]),[]])
            g[2].append((k,r["claim_start"],r["claim_end"],r["claim_text"]))
        cfg=AutoConfig.from_pretrained(L.MODEL,revision=L.REV);cfg.reference_compile=False
        tok=AutoTokenizer.from_pretrained(L.MODEL,revision=L.REV,use_fast=True)
        b=AutoModelForTokenClassification.from_pretrained(L.MODEL,revision=L.REV,config=cfg,torch_dtype=torch.float16,attn_implementation="sdpa").cuda()
        m=PeftModel.from_pretrained(b,str(sub/"adapter")).eval()
        done=0
        with torch.inference_mode():
            for r in L.records(args.responses):
                g=groups.pop(str(r["id"]),None)
                if g is None:continue
                prompt,sid,claims=g;answer=r["response"]
                if sid!=str(r["source_id"]) or r["quality"]!="good" or r["split"]!=("test" if split=="test" else "train"):raise ValueError("Wrong source/split")
                enc=tok(prompt,answer,return_offsets_mapping=True,return_tensors="pt",truncation=False)
                if enc.input_ids.shape[1]>4096:raise ValueError("Evidence exceeds evaluator limit; no silent truncation")
                offsets=[(i,a,b) for i,(seg,(a,b)) in enumerate(zip(enc.sequence_ids(),enc.offset_mapping[0].tolist())) if seg==1 and b>a]
                inputs={k:enc[k].cuda() for k in ("input_ids","attention_mask")}
                for name in names:
                    missing=[c for c in claims if name not in scores[c[0]]]
                    if not missing:continue
                    if name=="frozen":
                        with m.disable_adapter(): logits=m(**inputs).logits
                    else:logits=m(**inputs).logits
                    ps=logits[0].float().softmax(-1)[:,1].cpu().tolist()
                    for k,lo,hi,txt in missing:
                        if answer[lo:hi]!=txt:raise ValueError(f"Offset mismatch: {k}")
                        scores[k][name]=max(ps[i] for i,a,b in offsets if a<hi and lo<b)
                done+=1
                if done%100==0:print(f"{split}: Lettuce {done} responses; {len(groups)} remaining",flush=True)
        if groups:raise ValueError("Missing raw responses")
    if any(set(v)!=set(names) or not all(0<=x<=1 for x in v.values()) for v in scores.values()):raise ValueError("Missing/invalid token scores")
    return scores

def main():
    import torch
    import lora_hybrid_detector as H
    import train_lettuce_summary_lora as L
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=["fit","test"],default="fit")
    ap.add_argument("--responses",type=Path,default=Path("../RAGTruth/dataset/response.jsonl"));args=ap.parse_args()
    out=Path("results/lettuce_evidence_lr_v1");out.mkdir(exist_ok=True)
    modelpath=out/"frozen_fit.joblib"
    if args.mode=="fit" and modelpath.exists():raise SystemExit("Fit already saved; use --mode test.")
    if args.mode=="test" and not modelpath.exists():raise SystemExit("Run --mode fit first.")
    l=H.lora;seen=set();pool,chunks=l.load_split("train",seen);vec=l.fit_vectorizer(chunks)
    def dataset(split):
        if split=="train":
            excluded={r["claim_id"] for r in l.deterministic_sample(pool,10000,42)}
            sums=sorted(r["claim_id"] for r in pool if r["task_type"]=="Summary")
            excluded.update(random.Random(42).sample(sums,10000))
            rows=l.deterministic_sample([r for r in pool if r["claim_id"] not in excluded],10000,91);cs=chunks
        else:rows,cs=l.load_split(split,seen)
        assert len(rows)=={"train":10000,"validation":10932,"test":18969}[split]
        cache=out/(split+"_features.joblib")
        ids=[str(r["claim_id"]) for r in rows];y=np.array(H.labels(rows))
        if cache.exists():
            keys,gold,x=joblib.load(cache)
            if keys!=ids or not np.array_equal(gold,y):raise ValueError("Cache mismatch")
            return rows,x,y
        print(f"Building {len(rows)} {split} feature rows",flush=True)
        H.prepare(vec,rows,cs)
        if split!="train":H.reuse_scores(rows,split)
        else:
            if not torch.cuda.is_available():raise SystemExit("CUDA required for missing model scores")
            ad=l.RESULTS_DIR/(H.RUN+"_adapter")
            tok=H.AutoTokenizer.from_pretrained(str(ad))
            b=H.AutoModelForSequenceClassification.from_pretrained(l.MODEL_ID,num_labels=2,ignore_mismatched_sizes=True,id2label={0:l.SUPPORTED,1:l.UNSUPPORTED},label2id=l.LABEL_TO_ID)
            m=H.PeftModel.from_pretrained(b,str(ad)).cuda().eval()
            for start in range(0,len(rows),500):
                batch=rows[start:start+500];l.score_claims(m,l.make_loader(batch,tok,256,1,False,43),batch,torch.device("cuda"))
                print("DeBERTa training scores:",start+len(batch),flush=True)
            del m,b;gc.collect();torch.cuda.empty_cache()
        ls=gather_lect(split,rows,args,L,torch)
        x=[dict(H.features(r),**ls[k]) for r,k in zip(rows,ids)]
        tmp=cache.with_suffix(".tmp");joblib.dump((ids,y,x),tmp);tmp.replace(cache)
        return rows,x,y
    if args.mode=="fit":
        _,x,y=dataset("train");enc=DictVectorizer();clf=LogisticRegression(max_iter=1000)
        clf.fit(enc.fit_transform(x),y)
        rows,x,y=dataset("validation")
        s=clf.predict_proba(enc.transform(x))[:,1];th=cutoff(y,s)
        thresholds={k:cutoff(y,[r[k] for r in x]) for k in ("frozen","adapter")}
    else:
        enc,clf,th,thresholds=joblib.load(modelpath);rows,x,y=dataset("test")
        s=clf.predict_proba(enc.transform(x))[:,1]
    flags={"learned_hybrid":s>=th}
    for k in thresholds:
        v=np.array([r[k] for r in x]);flags[k+"_fixed"]=v>0.5;flags[k+"_validation_cutoff"]=v>=thresholds[k]
    res={}
    for scope in ["Overall","QA","Summary","Data2txt"]:
        ix=np.array([scope=="Overall" or r["task_type"]==scope for r in rows])
        res[scope]={k:metrics(y[ix],f[ix]) for k,f in flags.items()}
    print(args.mode,"(unsupported positive); hybrid cutoff",th)
    for k,m in res["Overall"].items():print(f"{k:26} P {m['precision']:.2%}  R {m['recall']:.2%}  F1 {m['f1']:.2%}")
    split="validation" if args.mode=="fit" else "test"
    (out/(split+"_metrics.json")).write_text(json.dumps(res,indent=2))
    with (out/(split+"_predictions.csv")).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["claim_id","task","gold","hybrid_risk","hybrid_flag","frozen_risk","adapter_risk"])
        for i,r in enumerate(rows):w.writerow([r["claim_id"],r["task_type"],int(y[i]),s[i],int(flags["learned_hybrid"][i]),x[i]["frozen"],x[i]["adapter"]])
    if args.mode=="fit":
        joblib.dump((enc,clf,th,thresholds),modelpath)
        ok=res["Overall"]["learned_hybrid"]["f1"]>max(v["f1"] for k,v in res["Overall"].items() if k!="learned_hybrid")
        print("Validation decision:", "PASS" if ok else "KEEP STANDALONE")
if __name__=="__main__":main()
