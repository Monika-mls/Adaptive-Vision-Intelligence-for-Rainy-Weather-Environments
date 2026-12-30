"""E19: blinded, training-only visual severity review. No model training or relabeling."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from vision.severity_phase2 import local_ordinal_e9 as e9

LABELS = tuple(e9.CLASSES) + ("Uncertain",)
N_PER_CLASS = 12
SEED = 42
FIELDS = ["pack_id","review_id","reviewer_code","visual_label"]
KEY_FIELDS = ["review_id","source","source_label","group","pixel_hash","path"]
CODES = ("A","B")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def sample_stratified(sources, n=N_PER_CLASS, seed=SEED):
    """Balanced strata, no duplicate scene/group or pixel across the audit."""
    if n<1 or not sources:raise ValueError("Invalid sampling settings")
    rng=random.Random(seed)
    picked=[]
    seen_pixels=set()
    for source,rows in sorted(sources.items()):
        seen_groups=set()
        for c in range(4):
            pool=sorted([r for r in rows if r["label"]==c],key=lambda r:str(r["path"]))
            rng.shuffle(pool)
            selected=[]
            for r in pool:
                if r["group"] in seen_groups or r["pixel_hash"] in seen_pixels:continue
                seen_groups.add(r["group"]);seen_pixels.add(r["pixel_hash"])
                selected.append({**r,"source":source})
                if len(selected)==n:break
            if len(selected)!=n:
                raise RuntimeError(f"Insufficient unique training images for {source}, {e9.CLASSES[c]}")
            picked.extend(selected)
    rng.shuffle(picked)
    return [{**r,"review_id":f"R{i:03d}"} for i,r in enumerate(picked,1)]


def load_nmrd_training(root, run):
    from vision.severity_phase2 import mixed_domain_e16 as e16
    from phase2_checks.prepare_nmrd_e15 import checked_path
    files=[run/"nmrd_candidate_train.csv",run/"nmrd_reserved_holdout.csv",run/"nmrd_partition_plan.csv"]
    if [sha(p) for p in files]!=[e16.TRAIN_SHA,e16.HOLDOUT_SHA,e16.PLAN_SHA]:
        raise RuntimeError("Expected exact original E15 metadata")
    train,held,plan=map(read_csv,files)
    e16.validate_partition_metadata(train,held,plan)
    # No held or quarantine image is opened.
    return [{"path":checked_path(root,r["relative_path"]),"label":e9.CLASSES.index(r["severity"]),
             "group":r["candidate_group_id"],"pixel_hash":r["pixel_sha256"],
             "width":int(r["width"]),"height":int(r["height"])} for r in train]


def make_image_files(row, dest):
    """Lossless, metadata-free original pixels and a native-resolution crop strip."""
    from PIL import Image,ImageOps
    with Image.open(row["path"]) as src:
        im=ImageOps.exif_transpose(src).convert("RGB")
        w,h=im.size
        hasher=hashlib.sha256(f"RGB:{w}:{h}:".encode())
        hasher.update(im.tobytes())
        if (w,h)!=(row["width"],row["height"]) or hasher.hexdigest()!=row["pixel_hash"]:
            raise RuntimeError(f"Training pixel fingerprint mismatch: {row['path']}")
        clean=Image.new("RGB",im.size)
        clean.paste(im)
    rid=row["review_id"]
    clean.save(dest/(rid+".png"))
    patches=[clean.crop(box) for box in e9.patch_boxes(w,h)]
    side=patches[0].width
    # No resampling: native pixel crops are displayed for finer rain evidence.
    strip=Image.new("RGB",(4*side+18,side),(30,30,30))
    for i,patch in enumerate(patches):
        strip.paste(patch,(i*(side+6),0))
    strip.save(dest/(rid+"_patches.png"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Visual rain review</title><style>
*{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;color:#152c33;background:#f2f5f6}main{max-width:1200px;margin:auto;padding:24px}
header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}h1{font-size:24px;margin:0}section{background:white;border:1px solid #d4dfe1;border-radius:14px;padding:20px;margin:16px 0}
p{line-height:1.5;margin:.5em 0} .controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button,select{font:inherit;padding:11px 15px;border:1px solid #aebfc1;border-radius:8px;background:white;color:#152c33;cursor:pointer}
button.active{background:#146c65;color:#fff;border-color:#146c65}button:disabled{opacity:.5;cursor:not-allowed}button.primary{background:#146c65;color:white;border:0}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #e0a844}
#full{width:100%;max-height:67vh;object-fit:contain;background:#182328;border-radius:8px}#patches{display:block;width:auto;max-width:100%;height:auto;margin-top:8px}
.progress{height:9px;background:#e1ebeb;border-radius:99px;overflow:hidden}.progress div{height:100%;background:#146c65}
#msg{min-height:1.5em;color:#9a4714}small{color:#435b64}details{padding-top:10px}a{color:#146c65} .label{font-weight:600}
</style></head><body><main>
<header><h1>Visual rain severity review</h1><label>Reviewer code <select id="code"><option value="">Choose</option><option>A</option><option>B</option></select></label></header>
<section><div class="controls"><strong id="count"></strong><span id="progressText"></span></div><div class="progress"><div id="bar"></div></div>
<p>Judge only <strong>visible rain-related degradation</strong>, not weather forecasts or scene brightness. Wet surfaces alone are not proof of visible rain.</p>
<details open><summary>Rating guide</summary><p><strong>No Rain:</strong> no convincing visible rain degradation. <strong>Light:</strong> sparse or faint streaks, mostly clear scene. <strong>Medium:</strong> clearly visible streaks or rain degradation, moderately obscured details. <strong>Heavy:</strong> dense or strong rain-related degradation, noticeably obscured details. <strong>Uncertain:</strong> evidence is insufficient, mixed, or not clearly due to rain.</p><small>Use both global and native crops. Do not consult another reviewer, filename labels, model outputs, or weather reports.</small></details></section>
<section><div class="controls"><strong id="imageId"></strong><a id="fullLink" target="_blank" rel="noopener">Open native image</a></div>
<img id="full" alt="Unlabeled scene"><div class="label">Native detail crops (upper-left, upper-right, lower-left, lower-right)</div><img id="patches" alt="Four unscaled native image crops">
</section><section>
<div class="label">Choose visible severity</div><div class="controls" id="choices"></div><p id="msg" role="status"></p>
<div class="controls"><button id="back">Previous</button><button id="next">Next</button><button id="unrated">Next unrated</button><button class="primary" id="export">Export answers CSV</button><label><small>Resume from exported CSV</small> <input type="file" id="resume" accept=".csv,text/csv"></label></div>
<small>Export whenever you pause. Keep the exported CSV; this page does not save automatically. Complete every image before analysis.</small></section>
</main><script>
const pack=__PACK__, ids=__IDS__, labels=["No Rain","Light","Medium","Heavy","Uncertain"];
let i=0, answers={};
const el=id=>document.getElementById(id);
function show(){
  const id=ids[i], done=Object.keys(answers).length;
  el("count").textContent="Image "+(i+1)+" / "+ids.length;
  el("progressText").textContent=done+" rated";el("code").disabled=done>0;
  el("bar").style.width=(100*done/ids.length)+"%";
  el("imageId").textContent=id;
  el("full").src="images/"+id+".png";el("fullLink").href=el("full").src;
  el("patches").src="images/"+id+"_patches.png";
  el("back").disabled=i===0;el("next").disabled=i===ids.length-1;
  for(const b of el("choices").children){b.classList.toggle("active",answers[id]===b.textContent);b.setAttribute("aria-pressed",answers[id]===b.textContent?"true":"false");}
}
for(const label of labels){const b=document.createElement("button");b.textContent=label;b.onclick=()=>{
  if(!el("code").value){el("msg").textContent="Choose your reviewer code first.";return;}
  answers[ids[i]]=label;el("msg").textContent="Recorded. Click Next to continue.";show();
};el("choices").append(b);}
el("code").onchange=()=>{el("msg").textContent="";show();};
el("back").onclick=()=>{if(i>0)i--;el("msg").textContent="";show();};
el("next").onclick=()=>{if(i<ids.length-1)i++;el("msg").textContent="";show();};
el("unrated").onclick=()=>{const n=ids.findIndex(id=>!answers[id]);if(n>=0){i=n;el("msg").textContent="";show();}else el("msg").textContent="All images rated. Export your answers.";};
el("export").onclick=()=>{
  const code=el("code").value;if(!code){el("msg").textContent="Choose your reviewer code.";return;}
  const lines=["pack_id,review_id,reviewer_code,visual_label",...ids.filter(id=>answers[id]).map(id=>[pack,id,code,answers[id]].join(","))];
  const url=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv"}));
  const a=document.createElement("a");a.href=url;a.download="e19_reviewer_"+code+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  el("msg").textContent="CSV export requested; "+Object.keys(answers).length+" of "+ids.length+" ratings included.";
};
el("resume").onchange=async e=>{
  try{
    const f=e.target.files[0];if(!f)return;if(Object.keys(answers).length&&!confirm("Replace the current answers with this saved CSV? Export current answers first if needed."))return;const lines=(await f.text()).trim().split(/\r?\n/);
    if(lines.shift()!=="pack_id,review_id,reviewer_code,visual_label")throw Error("Invalid CSV header");
    let loaded={},code=null;
    for(const line of lines){const fields=line.split(",");if(fields.length!==4)throw Error("Invalid row");
      const [p,id,c,l]=fields;if(p!==pack||!ids.includes(id)||!["A","B"].includes(c)||!labels.includes(l)||id in loaded||(code&&code!==c))throw Error("Wrong pack or invalid rating");
      code=c;loaded[id]=l;
    }
    if(!code)throw Error("No saved ratings");
    answers=loaded;el("code").value=code;i=ids.findIndex(id=>!answers[id]);if(i<0)i=0;show();el("msg").textContent="Resumed "+Object.keys(answers).length+" ratings.";
  }catch(err){el("msg").textContent="Resume failed: "+err.message;}finally{e.target.value="";}
};
show();
</script></body></html>"""


def prepare(args):
    from vision.severity_phase2.dataset import DEFAULT_MANIFEST
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    sources={"RealRain":train}
    if not args.realrain_only:
        if not args.nmrd_root or not args.e15_run or not args.confirm_nmrd_use:
            raise ValueError("NMRD requires --nmrd-root, --e15-run, and confirmed permitted local review use")
        sources["NMRD"]=load_nmrd_training(args.nmrd_root,args.e15_run)
    chosen=sample_stratified(sources)
    if {r["pixel_hash"] for r in chosen}&{r["pixel_hash"] for r in val}:
        raise RuntimeError("Selected training review overlaps original validation pixels")
    out=Path("outputs/severity_phase2/e19_visual_audit")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pack=out/"review_pack"
    images=pack/"images"
    images.mkdir(parents=True,exist_ok=False)
    key=[]
    for r in chosen:
        make_image_files(r,images)
        key.append({"review_id":r["review_id"],"source":r["source"],"source_label":e9.CLASSES[r["label"]],
                    "group":r["group"],"pixel_hash":r["pixel_hash"],"path":str(r["path"])})
        if len(key)%12==0:print(f"Prepared {len(key)}/{len(chosen)} blind images",flush=True)
    write_csv(out/"private_key.csv",key,KEY_FIELDS)
    pack_id=sha(out/"private_key.csv")
    ids=[r["review_id"] for r in key]
    (pack/"review.html").write_text(HTML.replace("__PACK__",json.dumps(pack_id)).replace("__IDS__",json.dumps(ids)),encoding="utf-8")
    (pack/"START_HERE.txt").write_text("Open review.html in your browser. Reviewer A and B rate independently. Export CSV often to save progress. Only share review_pack if permitted by all dataset terms; never share private_key.csv with reviewers. Return both complete CSV files to the study coordinator.",encoding="utf-8")
    write_json(out/"config.json",{"experiment":"E19","pack_id":pack_id,"sample_size":len(key),"strata_size":N_PER_CLASS,
        "sources":sorted(sources),"seed":SEED,"manifest_sha256":e9.MANIFEST_SHA,
        "nmrd_use_user_attested":not args.realrain_only,"nmrd_license_independently_verified":False,
        "validation_pixels_opened":False,"reserved_nmrd_pixels_opened":False,"training_performed":False})
    print("Status: review pack prepared\nOutput:",out,flush=True)


def parse_reviewer(path, pack_id, ids, code):
    rows=read_csv(path)
    if len(rows)!=len(ids):raise ValueError(f"Reviewer {code}: expected {len(ids)} complete ratings")
    found={}
    for r in rows:
        if set(r)!=set(FIELDS) or r["pack_id"]!=pack_id or r["reviewer_code"]!=code or r["review_id"] not in ids or r["visual_label"] not in LABELS:
            raise ValueError(f"Reviewer {code}: wrong pack/code or invalid row")
        if r["review_id"] in found:raise ValueError(f"Reviewer {code}: duplicate image ID")
        found[r["review_id"]]=r["visual_label"]
    if set(found)!=set(ids):raise ValueError(f"Reviewer {code}: incomplete or duplicate review")
    return found


def summarize(key,a,b):
    n=len(key)
    if not n:raise ValueError("Empty audit")
    counts=Counter()
    matrices={code:{c:{x:0 for x in LABELS} for c in e9.CLASSES} for code in CODES}
    human={x:{y:0 for y in LABELS} for x in LABELS}
    for row in key:
        rid=row["review_id"];original=row["source_label"];x,y=a[rid],b[rid]
        matrices["A"][original][x]+=1;matrices["B"][original][y]+=1
        human[x][y]+=1
        counts["reviewer_agreement_all"]+=int(x==y)
        counts["a_agrees_source"]+=int(x==original);counts["b_agrees_source"]+=int(y==original)
        if "Uncertain" in (x,y):counts["at_least_one_uncertain"]+=1
        elif x!=y:counts["reviewers_disagree_both_certain"]+=1
        elif x==original:counts["both_agree_source"]+=1
        else:counts["both_agree_different_label"]+=1
    observed=counts["reviewer_agreement_all"]/n
    expected=sum(sum(human[x].values())*sum(human[y][x] for y in LABELS) for x in LABELS)/(n*n)
    metrics={k:counts[k] for k in ("reviewer_agreement_all","a_agrees_source","b_agrees_source","at_least_one_uncertain",
                                   "reviewers_disagree_both_certain","both_agree_source","both_agree_different_label")}
    return {"n":n,"counts":metrics,"proportions":{k:v/n for k,v in metrics.items()},
            "cohen_kappa_including_uncertain":(observed-expected)/(1-expected) if expected<1 else None,
            "source_vs_reviewer_counts":matrices,"reviewer_a_vs_b_counts":human}


def analyze(args):
    if not (args.run and args.reviewer_a and args.reviewer_b):
        raise ValueError("--analyze requires --run, --reviewer-a and --reviewer-b")
    config=json.loads((args.run/"config.json").read_text(encoding="utf-8"))
    key_path=args.run/"private_key.csv"
    if config.get("experiment")!="E19" or sha(key_path)!=config["pack_id"]:
        raise RuntimeError("Review key or config changed")
    key=read_csv(key_path)
    ids={r["review_id"] for r in key}
    if len(ids)!=len(key) or len(key)!=config["sample_size"]:raise RuntimeError("Invalid key")
    a=parse_reviewer(args.reviewer_a,config["pack_id"],ids,"A")
    b=parse_reviewer(args.reviewer_b,config["pack_id"],ids,"B")
    report={"status":"completed","experiment":"E19","interpretation":"Agreement audit, not verified meteorological truth; no label changes.",
            "overall":summarize(key,a,b),
            "by_source":{s:summarize([r for r in key if r["source"]==s],a,b) for s in config["sources"]},
            "by_source_and_class":{s:{c:summarize([r for r in key if r["source"]==s and r["source_label"]==c],a,b)
                                       for c in e9.CLASSES} for s in config["sources"]},
            "validation_pixels_opened":False,"reserved_nmrd_pixels_opened":False,
            "deployment_changed":False,"training_performed":False,"independent_test_validated":False}
    results=args.run/"analysis"
    results.mkdir(exist_ok=False)
    write_json(results/"summary.json",report)
    # Include only anonymous IDs/source labels/ratings, no image paths or pixels in uploadable analysis.
    rows=[{"review_id":r["review_id"],"source":r["source"],"source_label":r["source_label"],
           "reviewer_a":a[r["review_id"]],"reviewer_b":b[r["review_id"]]} for r in key]
    write_csv(results/"review_comparison.csv",rows,["review_id","source","source_label","reviewer_a","reviewer_b"])
    print(json.dumps({s:report["by_source"][s]["counts"] for s in config["sources"]},indent=2))
    print("Status: completed\nOutput:",results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true");modes.add_argument("--analyze",action="store_true")
    p.add_argument("--realrain-only",action="store_true")
    p.add_argument("--nmrd-root",type=Path);p.add_argument("--e15-run",type=Path)
    p.add_argument("--confirm-nmrd-use",action="store_true")
    p.add_argument("--run",type=Path);p.add_argument("--reviewer-a",type=Path);p.add_argument("--reviewer-b",type=Path)
    args=p.parse_args()
    if args.prepare:prepare(args)
    else:analyze(args)


if __name__=="__main__":main()
