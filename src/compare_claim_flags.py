"""Compare saved LettuceDetect adapter and DeBERTa hybrid decisions. Run from repo root."""
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path("results")
L = ROOT/"lettuce_summary_lora_v1/exploratory_adapter_full_test.csv"
H = ROOT/"deberta_lora_hybrid_10000_test_predictions.csv"

def read(path):
    if not path.is_file():
        raise SystemExit(f"Missing saved predictions: {path.resolve()}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = row["claim_id"].strip()
            if not key or key in rows: raise ValueError(f"Missing/duplicate ID in {path}: {key}")
            rows[key] = row
        return rows

def bit(value, labels):
    if value not in labels: raise ValueError(f"Unknown label: {value}")
    return value == labels[1]

def counts(c, rule):
    tp = sum(n for (g,l,h),n in c.items() if g and rule(l,h))
    fp = sum(n for (g,l,h),n in c.items() if not g and rule(l,h))
    fn = sum(n for (g,l,h),n in c.items() if g and not rule(l,h))
    return tp, fp, fn

def main():
    left,right = read(L),read(H)
    if left.keys()!=right.keys() or len(left)!=18969: raise ValueError("Test claim ID sets differ or are incomplete.")
    scopes = {s:Counter() for s in ("Overall","QA","Summary","Data2txt")}
    disagreements=[]
    for k,u in left.items():
        v=right[k]; g=bit(u["is_unsupported"],("False","True"))
        if g!=bit(v["true_label"],("supported","unsupported")): raise ValueError(f"Gold mismatch: {k}")
        risk=float(u["max_unsupported_token_score"])
        if not 0<=risk<=1: raise ValueError(f"Invalid score: {k}")
        l=risk>0.5; h=bit(v["predicted_label"],("supported","unsupported"))
        task=v["task_type"]
        if task not in ("QA","Summary","Data2txt"):raise ValueError(task)
        for scope in ("Overall",task): scopes[scope][g,l,h]+=1
        if h!=l: disagreements.append([k,task,v["true_label"],l,h,v.get("claim_text","")])
    c=scopes["Overall"]
    if counts(c,lambda l,h:l)!=(1041,513,519) or counts(c,lambda l,h:h)!=(874,1635,686):
        raise ValueError("Totals differ from the two reported runs; verify the input files.")
    for scope,c in scopes.items():
        print(f"\n{scope}: {c[1,1,1]} unsupported caught by both; {c[1,1,0]} Lettuce-only; "
              f"{c[1,0,1]} hybrid-only; {c[1,0,0]} missed by both.")
        print(f"Adding hybrid-only flags recovers {c[1,0,1]} unsupported claims and adds {c[0,0,1]} false alarms.")
        for name,rule in [('Lettuce',lambda l,h:l),('Hybrid',lambda l,h:h),('Either flags',lambda l,h:l or h),('Both flag',lambda l,h:l and h)]:
            t,f,m=counts(c,rule); print(f"  {name:12} precision {t/max(1,t+f):.2%}  recall {t/max(1,t+m):.2%}  F1 {2*t/max(1,2*t+f+m):.2%}")
    dest=ROOT/"lettuce_hybrid_test_disagreements.csv"
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["claim_id","task_type","gold","lettuce_flag","hybrid_flag","claim_text"]);w.writerows(disagreements)
    print(f"\nSaved {len(disagreements):,} disagreements: {dest}")
if __name__=="__main__":main()
