"""D6B: integrity, placeholder-box, and ignore-mask audit. No inference or training."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath

ANNOTATION_SHA = "6508660d1c6e782f224a16bf577bbff67be4020186b9213eb06fe670a938c286"
MANIFEST_SHA = "0ae83f4d134d544864779a0ebc113fe8675fc8500404b251c74bcab956612945"
EXPECTED_IMAGES = {"train": 180, "validation": 90, "holdout": 120}
EXPECTED_VALID = {"train": 1066, "validation": 483, "holdout": 660}
KINDS = ("full", "no_dontcare", "only_dontcare")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def safe_relative(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name,
            f"Unsafe path: {name}")
    return Path(*p.parts)

def checked_bytes(path, expected_hash, expected_size=None):
    b = path.read_bytes()
    require(sha(b) == expected_hash, f"SHA256 mismatch: {path}")
    if expected_size is not None:
        require(len(b) == int(expected_size), f"Size mismatch: {path}")
    return b

def filter_annotations(data):
    images = {i["id"]: i for i in data["images"]}
    categories = {c["id"]: c["name"] for c in data["categories"]}
    require(len(images) == len(data["images"]), "Duplicate image ID.")
    require(len(set(a["id"] for a in data["annotations"])) == len(data["annotations"]),
            "Duplicate annotation ID.")
    valid, removed = [], []
    by_split, removed_by_split = defaultdict(Counter), defaultdict(Counter)
    for a in data["annotations"]:
        im = images[a["image_id"]]
        label = categories[a["category_id"]]
        # Remove only the known demonstrably empty sentinel, not arbitrary difficult objects.
        if a["bbox"] == [1000, 1000, -1000, -1000] and a["area"] == 0 and not a["segmentation"]:
            removed.append(a["id"])
            removed_by_split[im["split"]][label] += 1
            continue
        x,y,w,h = a["bbox"]
        require(all(math.isfinite(v) for v in (x,y,w,h,a["area"])) and
                x >= 0 and y >= 0 and w > 0 and h > 0 and a["area"] > 0 and
                x+w <= im["width"] and y+h <= im["height"] and a["iscrowd"] == 0,
                f"Unexpected malformed annotation {a['id']}")
        valid.append(a)
        by_split[im["split"]][label] += 1
    return {**data, "annotations": valid}, removed, by_split, removed_by_split

def compute_dhash(image):
    from PIL import Image
    a = list(image.convert("L").resize((9,8), Image.Resampling.LANCZOS).getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(a[y*9+x+1] > a[y*9+x])
    return bits

def duplicate_candidates(records, threshold=5):
    out=[]
    for a,b in itertools.combinations(records,2):
        if a["split"] == b["split"]:
            continue
        distance = (a["dhash"] ^ b["dhash"]).bit_count()
        if distance <= threshold:
            out.append({"distance": distance, "image_a": a["path"], "split_a": a["split"],
                        "image_b": b["path"], "split_b": b["split"]})
    return sorted(out, key=lambda r: (r["distance"],r["image_a"],r["image_b"]))

def load_mask(content, size):
    from PIL import Image
    import numpy as np
    with Image.open(io.BytesIO(content)) as im:
        require(im.format == "PNG" and im.size == size, "Mask format or dimensions mismatch.")
        a = np.asarray(im).copy()
    if a.ndim == 3:
        require(a.shape[2] in (3,4) and np.all(a[:,:,0] == a[:,:,1]) and np.all(a[:,:,0] == a[:,:,2]),
                "Unexpected non-grayscale mask; inspect encoding.")
        if a.shape[2] == 4:
            require(np.all(a[:,:,3] == 255), "Unexpected nonopaque mask.")
        a = a[:,:,0]
    require(a.ndim == 2 and a.dtype.kind in ("u","i","b") and a.min() >= 0 and a.max() <= 65535,
            "Unexpected mask encoding.")
    return a.astype(np.int32, copy=False)

def update_hist(counter, arr):
    import numpy as np
    if arr.size:
        vals, n = np.unique(arr, return_counts=True)
        counter.update({int(k):int(v) for k,v in zip(vals,n)})

def audit(root, out):
    from PIL import Image
    import numpy as np
    source = json.loads(checked_bytes(root / "annotations.json", ANNOTATION_SHA))
    rows = list(csv.DictReader(io.StringIO(checked_bytes(root / "manifest.csv", MANIFEST_SHA).decode("utf-8-sig"))))
    require(len(rows) == 390, "Expected 390 image manifest rows.")
    by_id = {int(r["image_id"]):r for r in rows}
    require(len(by_id)==390, "Duplicate manifest ID.")
    images = {im["id"]:im for im in source["images"]}
    require(set(by_id)==set(images), "Image/manifest ID mismatch.")
    require(Counter(im["split"] for im in images.values()) == EXPECTED_IMAGES, "Split counts changed.")
    locations = defaultdict(set)
    for im in images.values():
        locations[im["location"]].add(im["split"])
    require(all(len(s)==1 for s in locations.values()), "Location crosses splits.")
    cleaned, removed, counts, removed_counts = filter_annotations(source)
    require(len(removed)==251 and {k:sum(v.values()) for k,v in counts.items()} == EXPECTED_VALID,
            "Corrected annotation counts differ from verified export.")
    masks = list(csv.DictReader((root / "mask_manifest.csv").open(encoding="utf-8-sig", newline="")))
    mask_index = {(int(r["image_id"]),r["kind"]):r for r in masks}
    require(len(masks)==1170 and set(mask_index)==set(itertools.product(images, KINDS)) and
            len(mask_index)==1170, "Mask manifest must contain three rows for each image.")
    image_records=[]
    hashes={}
    mask_hists={k:Counter() for k in KINDS}
    only_changed=Counter()
    only_unchanged=Counter()
    changed_hist=Counter()
    full_changed=Counter()
    no_changed=Counter()
    full_box_labels=Counter()
    missing_label_pixels=[]
    mask_examples=[]
    annotations_by_image=defaultdict(list)
    for ann in cleaned["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)
    for idx, im in enumerate(source["images"],1):
        r=by_id[im["id"]]
        require(all(str(im[k])==r[k] for k in ("split","sequence","location")) and r["path"]==im["file_name"],
                f"Manifest mismatch: {im['id']}")
        rel=safe_relative(r["path"])
        b=checked_bytes(root/"images"/rel,r["sha256"],r["bytes"])
        require(r["sha256"] not in hashes,"Exact duplicate image.")
        hashes[r["sha256"]]=r["path"]
        size=(im["width"], im["height"])
        with Image.open(io.BytesIO(b)) as img:
            require(img.format=="PNG" and img.size==size, f"RGB dimensions/format mismatch: {rel}")
            dh=compute_dhash(img)
        image_records.append({"path":r["path"],"split":r["split"],"dhash":dh})
        planes={}
        for kind in KINDS:
            row=mask_index[(im["id"],kind)]
            expected="masks/"+kind+"/"+r["path"]
            require(row["mask_path"]==expected and row["image_path"]==r["path"],
                    f"Mask path/identity mismatch: {expected}")
            plane=load_mask(checked_bytes(root/safe_relative(expected),row["sha256"],row["bytes"]),size)
            planes[kind]=plane
            update_hist(mask_hists[kind],plane)
        full,no,only=(planes[k] for k in KINDS)
        changed=full!=no
        update_hist(only_changed,only[changed])
        update_hist(only_unchanged,only[~changed])
        update_hist(full_changed,full[changed])
        update_hist(no_changed,no[changed])
        changed_hist["images_with_difference"] += bool(changed.any())
        changed_hist["pixels_changed"] += int(changed.sum())
        changed_hist["total_pixels"] += int(changed.size)
        # Inspect original instance grayscale labels inside annotated boxes, without interpreting ignore masks.
        for a in annotations_by_image[im["id"]]:
            x,y,w,h=map(int,a["bbox"])
            value=int(a["original_grayscale_value"])
            full_box_labels["valid_records"]+=1
            if not np.any(full[y:y+h,x:x+w]==value):
                full_box_labels["label_absent_in_box"]+=1
                if len(missing_label_pixels)<30:
                    missing_label_pixels.append(a["id"])
        if idx<=2:
            mask_examples.append({"path":r["path"],"values":{k:sorted(int(v) for v in np.unique(m)) for k,m in planes.items()}})
        if idx%50==0 or idx==390:
            print(f"Verified RGB and mask hashes for {idx}/390 images",flush=True)
    pairs=duplicate_candidates(image_records)
    out.mkdir(parents=True,exist_ok=False)
    (out/"cleaned_annotations.json").write_text(json.dumps(cleaned,separators=(",",":")),encoding="utf-8")
    with (out/"near_duplicate_candidates.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["distance","image_a","split_a","image_b","split_b"]); w.writeheader();w.writerows(pairs)
    report={
        "status":"audit_completed_mask_semantics_pending",
        "image_counts":EXPECTED_IMAGES,"valid_box_counts":EXPECTED_VALID,"removed_empty_annotations":len(removed),
        "removed_ids":removed,"class_counts":{k:dict(v) for k,v in counts.items()},
        "removed_class_counts":{k:dict(v) for k,v in removed_counts.items()},
        "locations_disjoint":True,"exact_duplicate_images":0,"images_verified":len(rows),"masks_verified":len(masks),
        "mask_values":{k:dict(v) for k,v in mask_hists.items()},
        "full_vs_no_dontcare":dict(changed_hist),
        "only_dontcare_values_on_changed_pixels":dict(only_changed),
        "only_dontcare_values_on_unchanged_pixels":dict(only_unchanged),
        "full_values_on_changed_pixels":dict(full_changed),"no_dontcare_values_on_changed_pixels":dict(no_changed),
        "instance_id_pixel_probe":dict(full_box_labels),"example_absent_instance_ids":missing_label_pixels,
        "mask_examples":mask_examples,
        "near_duplicate_method":"cross-split 64-bit dHash Hamming distance <= 5; candidate screening only",
        "near_duplicate_candidate_count":len(pairs),
        "mask_semantics_validated":False,
        "training_performed":False,"evaluation_performed":False,"holdout_used_for_inference":False,
        "cleaned_annotations_sha256":sha((out/"cleaned_annotations.json").read_bytes())}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Output:",out)
    print("Status:",report["status"])
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default="datasets/aau_rainsnow")
    args=parser.parse_args()
    out=Path("outputs/aau_d6b_audit")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    audit(Path(args.root),out)
if __name__=="__main__":
    main()
