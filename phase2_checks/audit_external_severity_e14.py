"""E14: audit a locally downloaded NMRD dataset before any model training or split."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

CLASSES = {"no_rain":"No Rain","light":"Light","medium":"Medium","heavy":"Heavy"}
EXTENSIONS = {".jpg",".jpeg",".png",".bmp",".tiff",".tif",".webp"}
MANIFEST = Path("datasets/severity_phase2/finalized/20261129_150405_836145/severity_phase2.csv")
MANIFEST_SHA = "bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97"
PAPER_COUNTS = {"No Rain":629,"Light":210,"Medium":248,"Heavy":193}
MAX_HAMMING = 8


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(path):
    """Exact pixel hash compatible with the original Phase II manifest; 128-bit dHash heuristic."""
    from PIL import Image, ImageOps
    import numpy as np
    with Image.open(path) as source:
        source.verify()
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
        w,h=im.size
        sha=hashlib.sha256()
        sha.update(f"RGB:{w}:{h}:".encode())
        sha.update(im.tobytes())
        gray=im.convert("L")
        horizontal=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS))
        vertical=np.asarray(gray.resize((8,9),Image.Resampling.LANCZOS))
        bits=np.concatenate(((horizontal[:,1:]>horizontal[:,:-1]).ravel(),
                             (vertical[1:,:]>vertical[:-1,:]).ravel()))
        signature=int.from_bytes(np.packbits(bits).tobytes(),"big")
    return {"width":w,"height":h,"pixel_sha256":sha.hexdigest(),"dhash128":f"{signature:032x}"}


def discover(root):
    """Only explicitly defined labeled folders; never infer labels from filenames."""
    root=Path(root)
    rows=[]
    missing=[]
    for folder,label in CLASSES.items():
        sub=root/folder
        if not sub.is_dir():
            missing.append(folder)
            continue
        for p in sorted(sub.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in EXTENSIONS:continue
            if not p.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Image outside dataset root: {p}")
            rows.append((p,label))
    return rows,missing


def manifest_index(path):
    if file_sha(path)!=MANIFEST_SHA:
        raise RuntimeError("Finalized manifest hash does not match E9/E13")
    index=defaultdict(list)
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            index[r["pixel_sha256"]].append({"split":r["split"],"severity":r["severity"],
                   "scene_group_id":r["scene_group_id"],"image_path":r["image_path"]})
    return index


def duplicate_candidates(rows):
    """Find exact and visually similar pairs; do not treat hashes as verified scene IDs."""
    signatures=[int(r["dhash128"],16) for r in rows]
    pairs=[]
    for i,a in enumerate(rows):
        for j in range(i+1,len(rows)):
            b=rows[j]
            exact=a["pixel_sha256"]==b["pixel_sha256"]
            distance=(signatures[i]^signatures[j]).bit_count()
            if exact or distance<=MAX_HAMMING:
                pairs.append({"image_a":a["relative_path"],"label_a":a["severity"],
                              "image_b":b["relative_path"],"label_b":b["severity"],
                              "exact_pixel_match":exact,"dhash_hamming":distance,
                              "different_labels":a["severity"]!=b["severity"]})
    return pairs


def write_csv(path,rows,fields):
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def git_revision(root):
    if not (root/".git").exists():return None
    try:
        r=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],text=True,capture_output=True,check=True,timeout=10)
        return r.stdout.strip()
    except (OSError,subprocess.SubprocessError):
        return None


def run(root, manifest, out):
    root=Path(root).resolve()
    if not root.is_dir():raise FileNotFoundError(f"Dataset directory not found: {root}")
    old=manifest_index(manifest)
    paths,missing=discover(root)
    rows,errors,old_matches=[],[],[]
    for i,(path,label) in enumerate(paths,1):
        rel=path.relative_to(root).as_posix()
        try:
            fp=fingerprint(path)
        except Exception as exc:
            errors.append({"relative_path":rel,"severity":label,"error":str(exc)})
            continue
        rows.append({"relative_path":rel,"severity":label,**fp})
        for match in old.get(fp["pixel_sha256"],[]):
            old_matches.append({"nmrd_path":rel,"nmrd_severity":label,**match})
        if i%100==0 or i==len(paths):print(f"NMRD audit {i}/{len(paths)}",flush=True)
    pairs=duplicate_candidates(rows)
    counts={c:sum(r["severity"]==c for r in rows) for c in CLASSES.values()}
    counts_discovered={c:sum(label==c for _,label in paths) for c in CLASSES.values()}
    unique={c:len({r["pixel_sha256"] for r in rows if r["severity"]==c}) for c in CLASSES.values()}
    exact_conflicts={r["image_a"] for r in pairs if r["exact_pixel_match"] and r["different_labels"]}|{r["image_b"] for r in pairs if r["exact_pixel_match"] and r["different_labels"]}
    licenses=[p.name for p in root.iterdir() if p.is_file() and p.name.lower().startswith(("license","licence","copying","terms"))]
    readme=[p.name for p in root.iterdir() if p.is_file() and p.name.lower().startswith("readme")]
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"nmrd_inventory.csv",rows,["relative_path","severity","width","height","pixel_sha256","dhash128"])
    write_csv(out/"unreadable_images.csv",errors,["relative_path","severity","error"])
    write_csv(out/"nmrd_duplicate_candidates.csv",pairs,["image_a","label_a","image_b","label_b","exact_pixel_match","dhash_hamming","different_labels"])
    write_csv(out/"exact_matches_finalized_realrain.csv",old_matches,["nmrd_path","nmrd_severity","split","severity","scene_group_id","image_path"])
    report={"status":"completed" if all(counts.values()) else "incomplete_data",
            "experiment":"E14_external_severity_inventory","dataset":"NMRD",
            "source_url":"https://github.com/raydison/natural-multilevel-rain-dataset-NMRD",
            "source_revision":git_revision(root),"dataset_root":str(root),
            "published_counts_not_download_verified":PAPER_COUNTS,
            "discovered_image_counts":counts_discovered,"decoded_image_counts":counts,
            "decoded_total":len(rows),"unique_exact_images_by_class":unique,
            "unique_exact_images_total":len({r["pixel_sha256"] for r in rows}),
            "missing_class_folders":missing,"unreadable_images":len(errors),
            "exact_duplicate_pairs":sum(r["exact_pixel_match"] for r in pairs),
            "exact_cross_label_conflict_images":len(exact_conflicts),
            "near_duplicate_candidate_pairs":sum(not r["exact_pixel_match"] for r in pairs),
            "near_duplicate_cross_label_candidates":sum(not r["exact_pixel_match"] and r["different_labels"] for r in pairs),
            "exact_matches_finalized_realrain":len({r["nmrd_path"] for r in old_matches}),
            "exact_matches_by_realrain_split":dict(Counter(r["split"] for r in old_matches)),
            "manifest_sha256":MANIFEST_SHA,"dhash_hamming_threshold":MAX_HAMMING,
            "readme_files":readme,"license_candidate_files":licenses,
            "dataset_license_verified":False,"capture_session_ids_verified":False,
            "cross_dataset_near_duplicate_check_performed":False,
            "prior_test_usage_verified":False,"splits_created":False,"training_performed":False,
            "dataset_modified":False,"independent_test_validated":False,
            "warning":"Exact hashes do not establish scene independence. Review near duplicates and capture provenance before splitting; folder labels are source labels, not validated physical rain rates."}
    with (out/"summary.json").open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nmrd-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--output-root",type=Path,default=Path("outputs/severity_phase2/e14_external_data"))
    a=p.parse_args()
    out=a.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report=run(a.nmrd_root,a.manifest,out)
    print(json.dumps(report,indent=2))
    print("Output:",out)
    print("Status:",report["status"])


if __name__=="__main__":
    main()
