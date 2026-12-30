"""E20: reference-based reviewer calibration, then fresh blinded RealRain training review."""
import argparse
import html
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from phase2_checks import review_severity_e19 as e19
from vision.severity_phase2 import local_ordinal_e9 as e9

E19_COMPARISON_SHA="125d99cfff0170abf19ccf4fc3668ee4ec8603654e2a6fe6c15d2292cb5d8f2e"
E19_SUMMARY_SHA="debdb1d5f06b23e7e05774e2125807ded02e89d24735cb5bdd6f3d1fa5d70869"
E12_RESIDUALS_SHA="9fd4ca0fe9f7462d6a99398d141cf01d49366c6bc915167c8b621b5e4509ceed"
SEED=2020
N=12
PREVIOUS={"n":48,"rainy_n":36,"reviewer_agreement":26,"both_certain_rainy_agreement":14,
          "both_match_source":19,"medium_both_certain_agreement":4,
          "medium_both_match_source":0,"no_rain_both_match_source":12}
RUBRIC="""<p>Rate <strong>visible rain-related image degradation</strong>, not rainfall rate, weather, wet roads, darkness, lens dirt, or scene texture.</p>
<ul><li><strong>No Rain:</strong> no convincing visible rain streaks or rain-related visibility loss.</li>
<li><strong>Light:</strong> faint/sparse or localized rain evidence; scene detail remains mostly clear.</li>
<li><strong>Medium:</strong> clear, widespread rain evidence with moderate rain-related degradation; most scene details still identifiable.</li>
<li><strong>Heavy:</strong> dense/strong rain evidence and substantial rain-related obscuration or visibility loss.</li>
<li><strong>Uncertain:</strong> cues conflict, rain vs other degradation is ambiguous, or the boundary cannot be justified from the image.</li></ul>
<p>Use the four anchor scenes as examples of <em>relative</em> severity within a scene. Their dataset labels are not proof of an absolute, calibrated rain intensity. Do not force a label because of them. If two categories seem equally plausible, choose Uncertain.</p>"""


def verify_previous(run, train):
    comparison=run/"analysis"/"review_comparison.csv"
    summary=run/"analysis"/"summary.json"
    if e19.sha(comparison)!=E19_COMPARISON_SHA or e19.sha(summary)!=E19_SUMMARY_SHA:
        raise RuntimeError("Expected exact completed E19 RealRain-only results uploaded earlier")
    cfg=json.loads((run/"config.json").read_text(encoding="utf-8"))
    key_path=run/"private_key.csv"
    if cfg.get("experiment")!="E19" or cfg.get("sources")!=["RealRain"] or cfg.get("sample_size")!=48 or e19.sha(key_path)!=cfg.get("pack_id"):
        raise RuntimeError("E19 key/config mismatch")
    key=e19.read_csv(key_path); results=e19.read_csv(comparison)
    k={r["review_id"]:r for r in key}
    if len(key)!=48 or len(k)!=48 or len(results)!=48 or len({r["review_id"] for r in results})!=48 or set(k)!={r["review_id"] for r in results}:
        raise RuntimeError("Unexpected E19 sample IDs")
    if Counter(r["source_label"] for r in key)!={c:12 for c in e9.CLASSES}:
        raise RuntimeError("Unexpected E19 class counts")
    source={(r["group"],r["pixel_hash"],e9.CLASSES[r["label"]]):str(r["path"]) for r in train}
    for r in results:
        old=k[r["review_id"]]
        if r["source"]!="RealRain" or old["source"]!="RealRain" or old["source_label"]!=r["source_label"] or (
                source.get((old["group"],old["pixel_hash"],old["source_label"]))!=old["path"]):
            raise RuntimeError("E19 review not mapped to exact original train row")
    if len({r["group"] for r in key})!=48 or len({r["pixel_hash"] for r in key})!=48:
        raise RuntimeError("Unexpected E19 repeated scene/pixel")
    return key


def complete(train):
    groups=defaultdict(list)
    for r in train:groups[r["group"]].append(r)
    return {g:sorted(rs,key=lambda r:r["label"]) for g,rs in groups.items()
            if sorted(r["label"] for r in rs)==list(range(4))}


def read_residuals(path, groups):
    if e19.sha(path)!=E12_RESIDUALS_SHA:raise RuntimeError("Use original E12 training_residuals.csv")
    rows=e19.read_csv(path)
    vals={}
    for r in rows:
        if r["severity"]!="Heavy":continue
        group=r["scene_group_id"]
        v=float(r["mae_rgb_8bit"])
        if group in vals or not math.isfinite(v) or v<0:raise RuntimeError("Invalid E12 heavy residual metadata")
        vals[group]=v
    if len(rows)!=2265 or len(vals)!=755 or set(vals)!=set(groups):
        raise RuntimeError("E12 training group mismatch")
    return vals


def choose_anchors(groups, residuals, excluded_groups, excluded_pixels):
    """One distinct complete anchor quartet per residual rank band; proxies are not labels."""
    ordered=sorted((g for g,rs in groups.items() if g not in excluded_groups and
                    not ({r["pixel_hash"] for r in rs}&excluded_pixels) and
                    len({r["pixel_hash"] for r in rs})==4),key=lambda g:(residuals[g],g))
    if len(ordered)<8:raise RuntimeError("Insufficient disjoint anchor candidates")
    selected=[]; used=set(excluded_pixels)
    for k in range(4):
        band=ordered[k*len(ordered)//4:(k+1)*len(ordered)//4]
        # Prefer the middle of this band's rank distribution.
        mid=(len(band)-1)/2
        for i in sorted(range(len(band)),key=lambda i:(abs(i-mid),i)):
            g=band[i]; pixels={r["pixel_hash"] for r in groups[g]}
            if not (pixels&used):
                selected.append(g);used.update(pixels);break
        else:raise RuntimeError("No nonoverlapping anchor in residual band")
    return selected


def fresh_sample(train,old,anchors):
    blocked_groups={r["group"] for r in old+anchors}
    blocked_pixels={r["pixel_hash"] for r in old+anchors}
    eligible=[r for r in train if r["group"] not in blocked_groups and r["pixel_hash"] not in blocked_pixels]
    return e19.sample_stratified({"RealRain":eligible},n=N,seed=SEED)


def anchors_html(groups, ids):
    parts=["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Rain severity calibration</title><style>
body{background:#f2f5f6;color:#152c33;font:16px system-ui;margin:0}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:26px}h2{font-size:20px}section{background:white;padding:16px;border:1px solid #d4dfe1;border-radius:12px;margin:16px 0}p,li{line-height:1.5}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto;border-radius:6px;display:block;margin:6px 0}a{color:#146c65}figcaption{font-weight:650}small{color:#435b64}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main><h1>Visual severity calibration</h1>""",RUBRIC,
        """<section><h2>Calibrate together before the blind review</h2><p>Discuss these four training scene examples and agree on how to apply the rubric. Notice the changes between paired images and how an equally named category can look different in a different scene. If an example does not visually match its label, acknowledge that uncertainty rather than treating the label as unquestionable truth.</p><p>After this discussion, open <a href="review.html">the fresh blinded review</a> separately as Reviewer A and B. Do not discuss those images or see each other's ratings. You may return to this same reference guide while rating.</p></section>"""]
    for i,g in enumerate(ids,1):
        parts.append(f'<section><h2>Reference scene {i}</h2><div class="grid">')
        for r in groups[g]:
            label=html.escape(e9.CLASSES[r["label"]])
            name=f"A{i:02d}_{r['label']}"
            parts.append(f'<figure><figcaption>{label} (dataset label)</figcaption><a href="anchors/{name}.png" target="_blank" rel="noopener"><img src="anchors/{name}.png" alt="{label} reference scene"></a><a href="anchors/{name}_patches.png" target="_blank" rel="noopener"><img src="anchors/{name}_patches.png" alt="Native patches"></a><small>Click image or crops to view at full size.</small></figure>')
        parts.append("</div></section>")
    parts.append("</main></html>")
    return "".join(parts)


def prepare(args):
    if args.e12_run is None or args.e19_run is None:raise ValueError("Both --e12-run and --e19-run required")
    from vision.severity_phase2.dataset import DEFAULT_MANIFEST
    train,val=e9.read_manifest(DEFAULT_MANIFEST)
    old=verify_previous(args.e19_run,train)
    groups=complete(train)
    residuals=read_residuals(args.e12_run/"training_residuals.csv",groups)
    ids=choose_anchors(groups,residuals,{r["group"] for r in old},{r["pixel_hash"] for r in old})
    anchor_rows=[r for g in ids for r in groups[g]]
    picked=fresh_sample(train,old,anchor_rows)
    if len(picked)!=48 or ({r["pixel_hash"] for r in picked+anchor_rows}&{r["pixel_hash"] for r in val}):
        raise RuntimeError("Review/anchor count or validation overlap mismatch")
    out=Path("outputs/severity_phase2/e20_calibrated_review")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    pack=out/"review_pack"; images=pack/"images"; anchor_dir=pack/"anchors"
    images.mkdir(parents=True,exist_ok=False);anchor_dir.mkdir()
    anchor_key=[]
    for i,g in enumerate(ids,1):
        for r in groups[g]:
            rid=f"A{i:02d}_{r['label']}"
            e19.make_image_files({**r,"review_id":rid},anchor_dir)
            anchor_key.append({"review_id":rid,"source":"RealRain","source_label":e9.CLASSES[r["label"]],
                               "group":g,"pixel_hash":r["pixel_hash"],"path":str(r["path"])})
    key=[]
    for r in picked:
        e19.make_image_files(r,images)
        key.append({"review_id":r["review_id"],"source":"RealRain","source_label":e9.CLASSES[r["label"]],
                    "group":r["group"],"pixel_hash":r["pixel_hash"],"path":str(r["path"])})
        if len(key)%12==0:print(f"Prepared {len(key)}/48 fresh blind images",flush=True)
    e19.write_csv(out/"private_key.csv",key,e19.KEY_FIELDS)
    e19.write_csv(out/"private_anchor_key.csv",anchor_key,e19.KEY_FIELDS)
    pack_id=e19.sha(out/"private_key.csv")
    (pack/"anchors.html").write_text(anchors_html(groups,ids),encoding="utf-8")
    text=e19.HTML.replace("__PACK__",json.dumps(pack_id)).replace("__IDS__",json.dumps([r["review_id"] for r in key]))
    text=text.replace('e19_reviewer_', 'e20_reviewer_').replace('<title>Visual rain review</title>','<title>Calibrated rain review</title>')
    # Preserve functionality of tested E19 reviewer controls, replace only the rating guidance.
    start=text.index("<details open><summary>Rating guide</summary>")
    end=text.index("</details>",start)+len("</details>")
    text=text[:start]+'<details open><summary>Calibrated rating guide</summary>'+RUBRIC+'<p><a href="anchors.html" target="_blank" rel="noopener">View calibration reference scenes</a></p></details>'+text[end:]
    (pack/"review.html").write_text(text,encoding="utf-8")
    e19.write_json(out/"config.json",{"experiment":"E20","pack_id":pack_id,"anchor_key_sha256":e19.sha(out/"private_anchor_key.csv"),
      "manifest_sha256":e9.MANIFEST_SHA,"e19_previous_summary_sha256":E19_SUMMARY_SHA,"e19_previous_comparison_sha256":E19_COMPARISON_SHA,
      "e12_residuals_sha256":E12_RESIDUALS_SHA,"n_review":48,"n_anchors":16,"seed":SEED,
      "excluded_e19_scene_count":48,"prior_review_and_anchor_overlap":False,"anchor_and_blind_overlap":False,
      "validation_pixels_opened":False,"nmrd_pixels_opened":False,"training_performed":False})
    print("Status: prepared\nOutput:",out,flush=True)


def advancement(key,a,b):
    rainy=[r for r in key if r["source_label"]!="No Rain"]
    metrics=e19.summarize(rainy,a,b)
    certain_agree=metrics["counts"]["both_agree_source"]+metrics["counts"]["both_agree_different_label"]
    medium=e19.summarize([r for r in key if r["source_label"]=="Medium"],a,b)
    medium_agree=medium["counts"]["both_agree_source"]+medium["counts"]["both_agree_different_label"]
    clear=e19.summarize([r for r in key if r["source_label"]=="No Rain"],a,b)
    agreed=Counter(a[r["review_id"]] for r in rainy if a[r["review_id"]]==b[r["review_id"]] and a[r["review_id"]]!="Uncertain")
    checks={"rainy_both_certain_agreement_at_least_26_of_36":certain_agree>=26,
            "medium_both_certain_agreement_at_least_6_of_12":medium_agree>=6,
            "no_rain_both_match_source_at_least_10_of_12":clear["counts"]["both_agree_source"]>=10,
            "each_rainy_class_has_at_least_4_agreed_ratings":all(agreed[c]>=4 for c in e9.CLASSES[1:])}
    return {"rainy":metrics,"rainy_both_certain_agreement":certain_agree,
            "medium_both_certain_agreement":medium_agree,"agreed_label_counts_among_original_rainy":dict(agreed),"checks":checks,
            "recommend_larger_training_label_review":all(checks.values()),
            "note":"Heuristic reproducibility criteria, not proof of correct labels or statistical significance."}


def analyze(args):
    if not (args.run and args.reviewer_a and args.reviewer_b):raise ValueError("Provide --run --reviewer-a --reviewer-b")
    cfg=json.loads((args.run/"config.json").read_text(encoding="utf-8"))
    key_path=args.run/"private_key.csv"
    if cfg.get("experiment")!="E20" or e19.sha(key_path)!=cfg.get("pack_id") or e19.sha(args.run/"private_anchor_key.csv")!=cfg.get("anchor_key_sha256"):
        raise RuntimeError("E20 key/config mismatch")
    key=e19.read_csv(key_path)
    if len(key)!=48 or Counter(r["source_label"] for r in key)!={c:12 for c in e9.CLASSES} or len({r["review_id"] for r in key})!=48:
        raise RuntimeError("Invalid fresh review key")
    ids={r["review_id"] for r in key}
    a=e19.parse_reviewer(args.reviewer_a,cfg["pack_id"],ids,"A")
    b=e19.parse_reviewer(args.reviewer_b,cfg["pack_id"],ids,"B")
    result={"status":"completed","experiment":"E20","prior_e19_descriptive":PREVIOUS,
            "overall":e19.summarize(key,a,b),"by_class":{c:e19.summarize([r for r in key if r["source_label"]==c],a,b) for c in e9.CLASSES},
            "advancement":advancement(key,a,b),
            "interpretation":"New randomly selected training scenes after calibration; E19 comparison is descriptive, not a paired or causal test.",
            "validation_pixels_opened":False,"training_performed":False,"deployment_changed":False,"independent_test_validated":False}
    out=args.run/"analysis";out.mkdir(exist_ok=False)
    e19.write_json(out/"summary.json",result)
    e19.write_csv(out/"review_comparison.csv",[{"review_id":r["review_id"],"source":r["source"],"source_label":r["source_label"],
          "reviewer_a":a[r["review_id"]],"reviewer_b":b[r["review_id"]]} for r in key],
          ["review_id","source","source_label","reviewer_a","reviewer_b"])
    print(json.dumps(result["advancement"]["checks"],indent=2))
    print("Status: completed\nOutput:",out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--prepare",action="store_true");mode.add_argument("--analyze",action="store_true")
    p.add_argument("--e12-run",type=Path);p.add_argument("--e19-run",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--reviewer-a",type=Path);p.add_argument("--reviewer-b",type=Path)
    a=p.parse_args()
    if a.prepare:prepare(a)
    else:analyze(a)
if __name__=="__main__":main()
