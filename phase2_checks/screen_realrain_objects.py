"""Prepare contact sheets for human screening of the 110 clean validation scenes."""
import argparse
import csv
from datetime import datetime
from pathlib import Path


def main():
    from PIL import Image, ImageDraw, ImageOps
    from vision.severity_phase2.dataset import (
        DEFAULT_MANIFEST, DEFAULT_DATA_ROOT, load_verified_manifest, resolve_image_path)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-page", type=int, default=16, choices=[8,12,16,20])
    a = p.parse_args()
    rows = [r for r in load_verified_manifest(DEFAULT_MANIFEST)
            if r["split"] == "validation" and r["severity"] == "No Rain"]
    rows.sort(key=lambda r:r["scene_group_id"])
    if len(rows) != 110 or len({r["scene_group_id"] for r in rows}) != len(rows):
        raise RuntimeError("Expected 110 distinct validation references")
    out = Path("outputs/detection_realrain_screen")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    columns, cell_w, cell_h = 4, 420, 305
    for start in range(0,len(rows),a.per_page):
        page = rows[start:start+a.per_page]
        canvas = Image.new("RGB",(columns*cell_w, ((len(page)+columns-1)//columns)*cell_h),"#191919")
        draw = ImageDraw.Draw(canvas)
        for i,r in enumerate(page):
            x = (i%columns)*cell_w
            y = (i//columns)*cell_h
            with Image.open(resolve_image_path(DEFAULT_DATA_ROOT,r["image_path"])) as im:
                thumb = ImageOps.contain(im.convert("RGB"),(cell_w-12,cell_h-28))
            canvas.paste(thumb,(x+(cell_w-thumb.width)//2,y+23))
            draw.text((x+7,y+5),f"{start+i+1:03d}  {r['scene_group_id']}",fill="white")
        canvas.save(out/f"page_{start//a.per_page+1:02d}.jpg",quality=90)
    with (out/"screening_template.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["scene_group_id","image_path","object_present","classes","notes"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"scene_group_id":row["scene_group_id"],"image_path":row["image_path"],
                             "object_present":"","classes":"","notes":""})
    print("Status: completed | Output:",out)
    print("Review manually; do not select based on detector confidence. Thumbnails are only for screening.")


if __name__ == "__main__":
    main()
