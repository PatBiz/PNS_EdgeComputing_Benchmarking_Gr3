#!/usr/bin/env python3
"""
check_preprocess.py - Vérifie que le prétraitement/décodage de detect_ball.py
donne les mêmes boîtes que model.predict() d'Ultralytics sur une même image.

    python check_preprocess.py --model yolo26n.pt --image photo.jpg --imgsz 320
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

import detect_ball as d

p = argparse.ArgumentParser()
p.add_argument("--model", default="yolo26n.pt")
p.add_argument("--image", required=True)
p.add_argument("--imgsz", type=int, default=320)
p.add_argument("--conf", type=float, default=0.25)
a = p.parse_args()

img = cv2.imread(a.image)
if img is None:
    raise SystemExit(f"Image illisible : {a.image}")

# 1) Référence : pipeline interne d'Ultralytics
ref = YOLO(a.model).predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
ref_boxes = np.concatenate([ref.boxes.xyxy.cpu().numpy(),
                            ref.boxes.conf.cpu().numpy()[:, None],
                            ref.boxes.cls.cpu().numpy()[:, None]], 1)

# 2) Notre pipeline
be = d.UltralyticsBackend(a.model)
x, r, pad = d.preprocess(img, a.imgsz, be.layout)
ours = d.unletterbox(d.decode(be.infer(x), a.conf), r, pad, img.shape)

print(f"Ultralytics : {len(ref_boxes)} détections | detect_ball : {len(ours)} détections")
for b in ours[np.argsort(-ours[:, 4])]:
    if len(ref_boxes) == 0:
        print("  aucune référence"); break
    # boîte de référence la plus proche (même classe)
    same = ref_boxes[ref_boxes[:, 5] == b[5]]
    if len(same) == 0:
        print(f"  cls {int(b[5])} score {b[4]:.2f} : pas d'équivalent"); continue
    j = np.abs(same[:, :4] - b[:4]).sum(1).argmin()
    err = np.abs(same[j, :4] - b[:4]).max()
    print(f"  cls {int(b[5]):>2} score {b[4]:.2f} / ref {same[j, 4]:.2f}  écart max {err:.1f} px")
print("OK si les écarts sont de l'ordre de 1-2 px et les scores quasi identiques.")
