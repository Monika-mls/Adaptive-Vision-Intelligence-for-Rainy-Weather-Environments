"""E15: read-only NMRD cross-dataset overlap audit and provisional grouping plan."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from phase2_checks.audit_external_severity_e14 import (
    CLASSES, MANIFEST, MANIFEST_SHA, MAX_HAMMING, file_sha, fingerprint, discover,
    duplicate_candidates, write_csv,
)

HOLDOUT_FRACTION=.20
BUFFER=10
FIELDS=["relative_path","severity","width","height","pixel_sha256","dhash128",
        "candidate_group_id","partition","reason"]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def checked_path(root, relative):
    p=Path(relative)
    if not relative or p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"Invalid relative path: {relative}")
    path=root/p
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path outside dataset root: {relative}")
    return path


def verify_inventory(root, e14_dir):
    report=json.loads((e14_dir/"summary.json").read_text(encoding="utf-8-sig"))
    if report.get("status")!="completed" or report.get("manifest_sha256")!=MANIFEST_SHA:
        raise RuntimeError("Expected completed E14 inventory for the same finalized manifest")
    rows=read_csv(e14_dir/"nmrd_inventory.csv")
    if len(rows)!=report["decoded_total"] or len({x["relative_path"] for x in rows})!=len(rows):
        raise RuntimeError("E14 inventory count or identity mismatch")
    discovered,missing=discover(root)
    current={p.relative_to(root).as_posix():label for p,label in discovered}
    if missing or current!={r["relative_path"]:r["severity"] for r in rows}:
        raise RuntimeError("NMRD file set differs from E14; rerun E14")
    for i,r in enumerate(rows,1):
        fp=fingerprint(checked_path(root,r["relative_path"]))
        if any(str(fp[k])!=r[k] for k in fp):
            raise RuntimeError(f"NMRD image changed since E14: {r['relative_path']}")
        if i%100==0 or i==len(rows):print(f"NMRD verification {i}/{len(rows)}",flush=True)
    return rows,report


def connected_components(rows,pairs):
    parent={r["relative_path"]:r["relative_path"] for r in rows}
    if len(parent)!=len(rows):raise ValueError("Duplicate relative paths")
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for p in pairs:
        a,b=find(p["image_a"]),find(p["image_b"])
        if a!=b:parent[max(a,b)]=min(a,b)
    groups=defaultdict(list)
    for r in rows:groups[find(r["relative_path"])].append(r)
    return [sorted(v,key=lambda x:x["relative_path"]) for _,v in sorted(groups.items())]


def sequential_roles(rows):
    """Preserve numerical order, not random image split. A heuristic, not capture metadata."""
    by=defaultdict(list)
    for r in rows:
        if r["severity"] not in CLASSES.values():raise ValueError("Unexpected class")
        stem=Path(r["relative_path"]).stem
        if not stem.isdecimal():raise ValueError("Expected sequential NMRD names; inspect alternate snapshot")
        by[r["severity"]].append((int(stem),r["relative_path"]))
    roles={}
    for c in CLASSES.values():
        group=sorted(by[c])
        if len(group)<5*BUFFER or len({n for n,_ in group})!=len(group):
            raise ValueError(f"Insufficient/ambiguous sequential indices for {c}")
        cut=int(len(group)*(1-HOLDOUT_FRACTION))
        # Keep buffer on BOTH sides of the chronological index boundary.
        for i,(_,path) in enumerate(group):
            roles[path]="candidate_train" if i<cut-BUFFER else (
                "reserved_holdout" if i>=cut+BUFFER else "boundary_buffer")
    return roles


def make_plan(rows, pairs, overlap):
    roles=sequential_roles(rows)
    plan=[]
    groups=connected_components(rows,pairs)
    for group in groups:
        paths=[r["relative_path"] for r in group]
        group_id="nmrd_"+hashlib.sha256("\n".join(paths).encode()).hexdigest()[:16]
        intended={roles[p] for p in paths}
        reason=None
        if any(p in overlap for p in paths):reason="possible_realrain_overlap"
        elif len({r["severity"] for r in group})>1:reason="cross_label_similarity_group"
        elif "boundary_buffer" in intended:reason="sequence_boundary_buffer"
        elif len(intended)>1:reason="similarity_group_crosses_sequence_boundary"
        for k,r in enumerate(group):
            if reason:
                part,why="quarantine",reason
            elif k==0:
                part,why=next(iter(intended)),"one_representative_per_similarity_component"
            else:
                part,why="quarantine","additional_similar_frame"
            plan.append({**r,"candidate_group_id":group_id,"partition":part,"reason":why})
    assert len(plan)==len(rows)
    return sorted(plan,key=lambda x:x["relative_path"])


def cross_overlap(rows, old_rows, datasets_root):
    """Scan only old finalized TRAIN/VALIDATION, not original test images."""
    nsign=[int(r["dhash128"],16) for r in rows]
    matches=[]
    for i,old in enumerate(old_rows,1):
        if old["split"] not in ("train","validation"):
            raise RuntimeError("Refusing to inspect non-development image")
        fp=fingerprint(checked_path(datasets_root,old["image_path"]))
        if fp["pixel_sha256"]!=old["pixel_sha256"] or (
            fp["width"],fp["height"])!=(int(old["width"]),int(old["height"])):
            raise RuntimeError(f"Old development image changed: {old['image_path']}")
        oldsign=int(fp["dhash128"],16)
        for r,sig in zip(rows,nsign):
            exact=r["pixel_sha256"]==fp["pixel_sha256"]
            distance=(sig^oldsign).bit_count()
            if exact or distance<=MAX_HAMMING:
                matches.append({"nmrd_path":r["relative_path"],"nmrd_severity":r["severity"],
                    "realrain_path":old["image_path"],"realrain_split":old["split"],
                    "realrain_severity":old["severity"],"realrain_scene_group":old["scene_group_id"],
                    "exact_pixel_match":exact,"dhash_hamming":distance})
        if i%100==0 or i==len(old_rows):print(f"RealRain cross-check {i}/{len(old_rows)}",flush=True)
    return matches


def run(root,e14_dir,datasets_root,manifest,out):
    for path in (root,e14_dir,datasets_root):
        if not path.is_dir():raise FileNotFoundError(path)
    if file_sha(manifest)!=MANIFEST_SHA:raise RuntimeError("Finalized manifest changed")
    old=read_csv(manifest)
    if Counter(r["split"] for r in old)!={"train":3100,"validation":440}:
        raise RuntimeError("Unexpected finalized development split")
    rows,audit=verify_inventory(root,e14_dir)
    pairs=duplicate_candidates(rows)
    if (len(pairs)!=audit["exact_duplicate_pairs"]+audit["near_duplicate_candidate_pairs"]):
        raise RuntimeError("Similarity pair count differs from E14")
    matches=cross_overlap(rows,old,datasets_root)
    blocked={x["nmrd_path"] for x in matches}
    plan=make_plan(rows,pairs,blocked)
    groups=connected_components(rows,pairs)
    counts={p:{c:sum(r["partition"]==p and r["severity"]==c for r in plan) for c in CLASSES.values()}
            for p in ("candidate_train","reserved_holdout","quarantine")}
    if not all(counts[p][c] for p in ("candidate_train","reserved_holdout") for c in CLASSES.values()):
        status="insufficient_partition"
    else:status="provisional_plan_created"
    # A single image per retained similarity component; never share component across subsets.
    train=[r for r in plan if r["partition"]=="candidate_train"]
    held=[r for r in plan if r["partition"]=="reserved_holdout"]
    assert len({r["candidate_group_id"] for r in train})==len(train)
    assert len({r["candidate_group_id"] for r in held})==len(held)
    assert not ({r["candidate_group_id"] for r in train}&{r["candidate_group_id"] for r in held})
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"nmrd_partition_plan.csv",plan,FIELDS)
    write_csv(out/"nmrd_candidate_train.csv",train,FIELDS)
    write_csv(out/"nmrd_reserved_holdout.csv",held,FIELDS)
    write_csv(out/"cross_dataset_matches.csv",matches,["nmrd_path","nmrd_severity","realrain_path",
              "realrain_split","realrain_severity","realrain_scene_group","exact_pixel_match","dhash_hamming"])
    report={"status":status,"experiment":"E15_nmrd_provisional_grouping",
        "source_url":audit["source_url"],"source_revision":audit["source_revision"],
        "nmrd_root":str(root.resolve()),"original_e14_inventory_sha256":file_sha(e14_dir/"nmrd_inventory.csv"),
        "finalized_manifest_sha256":MANIFEST_SHA,"external_images_verified":len(rows),
        "old_development_images_verified":len(old),
        "similarity_component_count":len(groups),"nontrivial_components":sum(len(g)>1 for g in groups),
        "largest_component":max(map(len,groups)), "near_duplicate_threshold":MAX_HAMMING,
        "cross_dataset_match_pairs":len(matches),"cross_dataset_match_images":len(blocked),
        "exact_cross_dataset_match_pairs":sum(r["exact_pixel_match"] for r in matches),
        "cross_dataset_match_pairs_by_old_split":dict(Counter(r["realrain_split"] for r in matches)),
        "partition_counts":counts,"partition_totals":{k:sum(v.values()) for k,v in counts.items()},
        "quarantine_reasons":dict(Counter(r["reason"] for r in plan if r["partition"]=="quarantine")),
        "holdout_fraction_before_quarantine":HOLDOUT_FRACTION,"sequence_buffer_each_side":BUFFER,
        "provisional_grouping_only":True,"capture_session_ids_verified":False,
        "dataset_license_verified":False,"dataset_license_confirmation_required_before_training":True,
        "prior_test_usage_verified":False,"original_test_images_read":False,
        "holdout_model_predictions_generated":False,"training_performed":False,
        "deployment_changed":False,"dataset_modified":False,"independent_test_validated":False,
        "candidate_train_sha256":file_sha(out/"nmrd_candidate_train.csv"),
        "reserved_holdout_sha256":file_sha(out/"nmrd_reserved_holdout.csv"),
        "warning":"Sequence indices and perceptual similarity are heuristic only; capture-session provenance and use rights still need verification. Do not claim independent test accuracy."}
    with (out/"summary.json").open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nmrd-root",type=Path,required=True)
    p.add_argument("--e14-run",type=Path,required=True)
    p.add_argument("--datasets",type=Path,default=Path("datasets"))
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--output-root",type=Path,default=Path("outputs/severity_phase2/e15_nmrd_grouping"))
    a=p.parse_args()
    out=a.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    r=run(a.nmrd_root,a.e14_run,a.datasets,a.manifest,out)
    print(json.dumps(r,indent=2))
    print("Output:",out,flush=True)


if __name__=="__main__":main()
