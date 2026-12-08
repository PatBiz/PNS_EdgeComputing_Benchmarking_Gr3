#!/usr/bin/env python3
"""
prepare_dataset.py - Convertit un ou plusieurs datasets annotés (Pascal VOC XML
ou YOLO txt, par exemple le dataset Mendeley « Object Detection - Tennis Ball »)
en un dataset YOLO à une seule classe (0: ball), séparé en train / val,
et génère le fichier ball.yaml pour l'entraînement.

    python prepare_dataset.py --src data_raw/mendeley --out datasets/ball

Plusieurs sources (ex. Mendeley + tes propres images annotées) :
    python prepare_dataset.py --src data_raw/mendeley data_raw/mes_images --out datasets/ball

Fonctionnement :
  - parcourt chaque source récursivement et associe chaque image à son
    annotation de même nom (.xml VOC ou .txt YOLO), où qu'elle soit dans l'arborescence ;
  - toutes les classes sont ramenées à 0 (ball) ;
  - les images sont relues avec OpenCV (orientation EXIF appliquée), réduites
    si leur plus grand côté dépasse --max-side, puis réenregistrées en JPEG ;
  - une image VOC dont la taille annotée est inversée par rapport à l'image
    décodée (photo de téléphone tournée via EXIF) est écartée et signalée,
    car ses boîtes seraient fausses ;
  - les images sans annotation sont ignorées, sauf --keep-unlabeled
    (elles deviennent alors des exemples négatifs, sans balle).

IMPORTANT (protocole) : ce dataset sert à l'entraînement et à la validation.
Les jeux de calibration INT8 et de test doivent venir de TES images,
prises avec la caméra de la plateforme, et ne jamais être mélangés ici.
"""
import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_voc(path):
    """Renvoie (largeur, hauteur annotées, [(x1, y1, x2, y2), ...]) en pixels."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append(tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
    return w, h, boxes


def parse_yolo(path):
    """Renvoie [(cx, cy, w, h), ...] normalisés."""
    boxes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append(tuple(float(v) for v in parts[1:5]))
    return boxes


def index_annotations(src):
    """stem -> chemin d'annotation (.xml prioritaire sur .txt)."""
    ann = {}
    for p in src.rglob("*"):
        if p.suffix.lower() == ".txt" and p.name.lower() not in {"classes.txt", "readme.txt"}:
            ann.setdefault(p.stem, p)
    for p in src.rglob("*.xml"):
        ann[p.stem] = p
    return ann


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="dossier(s) source décompressé(s)")
    ap.add_argument("--out", default="datasets/ball")
    ap.add_argument("--val", type=float, default=0.2, help="fraction pour la validation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=1280, help="0 = pas de réduction")
    ap.add_argument("--keep-unlabeled", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    if (out / "images").exists() and any((out / "images").rglob("*.jpg")):
        sys.exit(f"{out} contient déjà des images : choisis un autre --out ou vide ce dossier.")

    items, stats = [], {"sans_annotation": 0, "exif_incoherent": 0, "illisible": 0, "boites": 0}
    for si, src in enumerate(Path(s) for s in a.src):
        if not src.is_dir():
            sys.exit(f"Source introuvable : {src}")
        ann = index_annotations(src)
        for img_path in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT):
            a_path = ann.get(img_path.stem)
            if a_path is None and not a.keep_unlabeled:
                stats["sans_annotation"] += 1
                continue
            items.append((si, img_path, a_path))

    if not items:
        sys.exit("Aucune image annotée trouvée. Vérifie --src (dossier décompressé ?).")

    random.Random(a.seed).shuffle(items)
    n_val = max(1, round(len(items) * a.val))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    for split, lst in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for si, img_path, a_path in lst:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)   # applique l'orientation EXIF
            if img is None:
                stats["illisible"] += 1
                continue
            h, w = img.shape[:2]

            yolo = []
            if a_path is not None and a_path.suffix.lower() == ".xml":
                aw, ah, boxes = parse_voc(a_path)
                if aw and ah and (aw, ah) != (w, h):
                    if (aw, ah) == (h, w):
                        stats["exif_incoherent"] += 1
                        print(f"  écartée (EXIF tourné, boîtes incohérentes) : {img_path}")
                        continue
                    # taille annotée différente mais proportionnelle : mise à l'échelle
                    sx, sy = w / aw, h / ah
                    boxes = [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in boxes]
                for x1, y1, x2, y2 in boxes:
                    x1, x2 = sorted((max(0, x1), min(w, x2)))
                    y1, y2 = sorted((max(0, y1), min(h, y2)))
                    if x2 - x1 < 1 or y2 - y1 < 1:
                        continue
                    yolo.append(((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
            elif a_path is not None:
                yolo = parse_yolo(a_path)

            if a.max_side and max(h, w) > a.max_side:
                r = a.max_side / max(h, w)
                img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)

            name = f"s{si}_{img_path.stem}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(out / "labels" / split / f"{name}.txt", "w") as f:
                for cx, cy, bw, bh in yolo:
                    f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            stats["boites"] += len(yolo)

    counts = {s: len(list((out / "images" / s).glob("*.jpg"))) for s in splits}
    yaml_path = out / "ball.yaml"
    yaml_path.write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: ball\n")
    summary = {"sources": a.src, "images": counts, **stats, "seed": a.seed,
               "val_fraction": a.val, "max_side": a.max_side}
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nFichier de config : {yaml_path}")
    if stats["exif_incoherent"]:
        print("Attention : des images ont été écartées pour cause d'orientation EXIF incohérente.")


if __name__ == "__main__":
    main()
