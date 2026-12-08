#!/usr/bin/env python3
"""
train_ball.py - Affinage de YOLO26n (poids COCO) sur la balle de tennis (1 classe).

    python train_ball.py --data datasets/ball/ball.yaml
    python train_ball.py --data datasets/ball/ball.yaml --epochs 3 --imgsz 320   # test rapide

À la fin :
  - les poids sont copiés dans models/ball_yolo26n.pt
  - les métriques de validation (mAP50, mAP50-95, précision, recall) et la
    configuration sont écrites dans models/ball_yolo26n.json

Sans GPU NVIDIA, l'entraînement tourne sur CPU (lent : compter de l'ordre
d'une à quelques minutes par epoch pour ~150 images à 640). Google Colab
avec un GPU gratuit convient très bien.
"""
import argparse
import json
import shutil
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="datasets/ball/ball.yaml")
    ap.add_argument("--model", default="yolo26n.pt", help="poids de départ (COCO)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20, help="arrêt si pas d'amélioration")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="ex. 0, cpu (défaut : auto)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="ball_yolo26n")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = a.device if a.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print(f"Entraînement sur : {'GPU ' + torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    model = YOLO(a.model)
    t0 = time.time()
    model.train(
        data=a.data, imgsz=a.imgsz, epochs=a.epochs, patience=a.patience,
        batch=a.batch, device=device, workers=a.workers, seed=a.seed, deterministic=True,
        single_cls=True,          # toute annotation = balle
        project=str(Path("runs/train").resolve()), name=a.name, exist_ok=True,
        plots=True, verbose=False,
    )
    train_s = time.time() - t0

    best = Path(model.trainer.best)
    run_dir = best.parent.parent
    out_dir = Path(a.out)
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{a.name}.pt"
    shutil.copy2(best, dst)

    # Validation finale sur le meilleur modèle
    m = YOLO(str(dst)).val(data=a.data, imgsz=a.imgsz, device=device, plots=False, verbose=False)
    metrics = {
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
    }
    info = {"weights": str(dst), "train_time_s": round(train_s, 1), "metrics_val": metrics,
            "args": vars(a), "device": str(device)}
    (out_dir / f"{a.name}.json").write_text(json.dumps(info, indent=2))

    print("\nMétriques sur le jeu de validation :")
    for k, v in metrics.items():
        print(f"  {k:>9} : {v:.3f}")
    print(f"\nModèle : {dst}")
    print(f"Courbes et exemples : {run_dir}")
    print("Rappel : ces chiffres sont mesurés sur la validation (dataset public), "
          "pas sur ton jeu de test pris avec la caméra de la plateforme.")


if __name__ == "__main__":      # nécessaire sous Windows (DataLoader multiprocess)
    main()
