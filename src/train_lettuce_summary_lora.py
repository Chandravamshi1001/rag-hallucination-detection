"""Run from RAGCheck root. Summary-only, original answer offsets, one fixed cutoff."""
import argparse, csv, json, random, math
from collections import defaultdict, Counter
from pathlib import Path

MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
REV = "bbd77832f52f9bd87546a3924c032467921f5c34"
def records(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.startswith("version https://git-lfs"):
                raise ValueError(f"Get the real dataset, not the LFS pointer: {path}")
            if line.strip(): yield json.loads(line)

def load(split, raw, limit=None):
    groups, ids = {}, set()
    for c in records(Path("data/processed") / (split+"_claims.jsonl")):
        if c["task_type"]!="Summary": continue
        cid=c["claim_id"]
        if cid in ids or c["split"]!=split: raise ValueError(f"Invalid claim {cid}")
        ids.add(cid)
        rid=str(c["response_id"]); g=groups.setdefault(rid,dict(prompt=c["prompt"],sid=str(c["source_id"]),claims=[]))
        if g["sid"]!=str(c["source_id"]) or g["prompt"]!=c["prompt"]: raise ValueError(cid)
        g["claims"].append((cid,c["claim_start"],c["claim_end"],c["claim_label"],c["claim_text"]))
    if limit:
        keep=set(random.Random(42).sample(sorted(ids),limit))
        for g in groups.values(): g["claims"]=[c for c in g["claims"] if c[0] in keep]
        groups={k:g for k,g in groups.items() if g["claims"]}
    for r in records(raw):
        g=groups.get(str(r["id"]))
        if g is None: continue
        if "answer" in g or str(r["source_id"])!=g["sid"] or r["quality"]!="good" or r["split"]!=("test" if split=="test" else "train"): raise ValueError(r["id"])
        g["answer"]=r["response"]; g["spans"]=[(s["start"],s["end"]) for s in r["labels"]]
        for cid,a,b,label,text in g["claims"]:
            if not (0<=a<b<=len(g["answer"]) and g["answer"][a:b]==text and label==("unsupported" if any(a<y and x<b for x,y in g["spans"]) else "supported")): raise ValueError(f"Bad span/label: {cid}")
    if not groups or any("answer" not in g for g in groups.values()): raise ValueError(f"Missing original responses: {split}")
    return list(groups.values())

def masks(seg,off,g):
    ix=[[] for _ in g["claims"]]; labels=[-100]*len(seg)
    for i,(k,(a,b)) in enumerate(zip(seg,off,strict=True)):
        if k!=1 or b<=a: continue
        for j,(_,lo,hi,_,_) in enumerate(g["claims"]):
            if a<hi and lo<b:
                ix[j].append(i)
                labels[i]=int(any(max(a,lo,x)<min(b,hi,y) for x,y in g["spans"]) or labels[i]==1)
    if not all(ix): raise ValueError("Claim has no answer tokens")
    return labels,ix

def metrics(rows):
    c=Counter((gold,score>0.5) for _,gold,score in rows)
    tp,fp,fn,tn=[c[i] for i in [(1,1),(0,1),(1,0),(0,0)]]
    return dict(n=len(rows),tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--responses",type=Path,default=Path("../RAGTruth/dataset/response.jsonl"))
    ap.add_argument("--mode",choices=["check","train","validate","test"],default="train")
    a=ap.parse_args(); out=Path("results/lettuce_summary_lora_v1"); adapter=out/"adapter"
    out.mkdir(parents=True,exist_ok=True)
    if a.mode=="train" and adapter.exists(): raise SystemExit("Adapter already exists: use --mode validate to resume evaluation.")
    if a.mode=="test":
        report=json.loads((out/"validation.json").read_text())
        if report["adapter"]["f1"]<=report["frozen"]["f1"]: raise SystemExit("Validation F1 did not improve: keep frozen model.")
        val=load("test",a.responses); train=[]
    else:
        val=load("validation",a.responses)
        train=load("train",a.responses,10000) if a.mode in ("train","check") else []
    if {g["sid"] for g in train}&{g["sid"] for g in val}: raise ValueError("Source leakage")
    n=sum(len(g["claims"]) for g in val); positives=sum(c[3]=="unsupported" for g in val for c in g["claims"])
    assert (n,positives)==((5002,258) if a.mode=="test" else (2574,130)),(n,positives)
    print(f"Training claims: {sum(len(g['claims']) for g in train):,}; evaluation: {n:,} ({positives} unsupported).",flush=True)
    if a.mode=="check": return
    import torch
    from transformers import AutoModelForTokenClassification,AutoTokenizer,AutoConfig
    from peft import get_peft_model,LoraConfig,PeftModel
    if not torch.cuda.is_available(): raise SystemExit("CUDA is required; use the project GPU environment.")
    torch.manual_seed(42); print("GPU:",torch.cuda.get_device_name(0),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,use_fast=True)
    cfg=AutoConfig.from_pretrained(MODEL,revision=REV);cfg.reference_compile=False
    assert tok.is_fast and cfg.model_type=="modernbert" and cfg.num_labels==2
    def base():
        return AutoModelForTokenClassification.from_pretrained(MODEL,revision=REV,config=cfg,torch_dtype=torch.float16,attn_implementation="sdpa").cuda()
    def encode(g):
        e=tok(g["prompt"],g["answer"],return_offsets_mapping=True,truncation=False)
        if len(e.input_ids)>4096: raise ValueError("Input exceeds original evaluator limit; evidence not truncated.")
        labels,ix=masks(e.sequence_ids(),e.offset_mapping,g)
        return {k:torch.tensor([e[k]],device="cuda") for k in ("input_ids","attention_mask")},labels,ix
    def evaluate(model,tag):
        model.eval(); rows=[]
        with torch.inference_mode():
            for k,g in enumerate(val,1):
                inputs,_,ix=encode(g); risk=model(**inputs).logits[0].float().softmax(-1)[:,1].cpu().tolist()
                if not all(map(math.isfinite,risk)): raise ValueError("Nonfinite scores")
                rows.extend((c[0],c[3]=="unsupported",max(risk[i] for i in idx)) for c,idx in zip(g["claims"],ix,strict=True))
                if k%50==0: print(f"{tag}: {k}/{len(val)} responses",flush=True)
        with (out/(tag+".csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["claim_id","is_unsupported","max_unsupported_token_score"]);w.writerows(rows)
        m=metrics(rows);print(tag,json.dumps(m),flush=True);return m
    if a.mode=="train":
        b=base(); b.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model=get_peft_model(b,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.05,target_modules=["Wqkv"],bias="none"))
        model.print_trainable_parameters();model.train()
        params=[p for p in model.parameters() if p.requires_grad]
        for p in params:p.data=p.data.float()
        opt=torch.optim.AdamW(params,lr=5e-5);scaler=torch.amp.GradScaler("cuda",init_scale=256)
        random.Random(42).shuffle(train)
        for k,g in enumerate(train):
            inputs,labels,_=encode(g)
            with torch.autocast("cuda",dtype=torch.float16):
                logits=model(**inputs).logits[0]
                loss=torch.nn.functional.cross_entropy(logits.float(),torch.tensor(labels,device="cuda"),ignore_index=-100)
            if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
            group=min(8,len(train)-(k//8)*8)
            scaler.scale(loss/group).backward()
            if (k+1)%8==0 or k+1==len(train):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,1.0)
                scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
            if (k+1)%25==0 or k==0:print(f"Train {k+1}/{len(train)} responses; loss {loss.item():.4f}",flush=True)
        model.save_pretrained(adapter);print("Saved:",adapter,flush=True)
        del model,b,params,opt,scaler,logits,loss,p;torch.cuda.empty_cache()
    model=base()
    if a.mode!="test": frozen=evaluate(model,"validation_frozen")
    tuned=PeftModel.from_pretrained(model,str(adapter))
    if a.mode=="test":
        m=evaluate(tuned,"test_summary")
        # Non-summary counts from user's completed official frozen run (QA + Data2txt).
        tp=m["tp"]+257+722;fp=m["fp"]+158+339;fn=m["fn"]+109+214
        result={"summary":m,"routed_overall_f1":2*tp/(2*tp+fp+fn),"overall_tp":tp,"overall_fp":fp,"overall_fn":fn}
        print(result);(out/"test.json").write_text(json.dumps(result,indent=2));return
    m=evaluate(tuned,"validation_adapter")
    (out/"validation.json").write_text(json.dumps(dict(frozen=frozen,adapter=m),indent=2))
    print("Validation gate:", "PASS: run --mode test" if m["f1"]>frozen["f1"] else "KEEP FROZEN",flush=True)
if __name__=="__main__":main()
