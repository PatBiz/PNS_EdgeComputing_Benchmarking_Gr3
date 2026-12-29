"""
Fine-tuning de YOLO26n (poids COCO) sur la balle de tennis (1 classe).
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


# Racine du dépôt : parents[2] = racine quand le script est lancé depuis les
# sources ; surchargeable (ex. /workspace dans le conteneur Docker).
REPO_ROOT = Path(os.environ.get("TRAINING_REPO_ROOT") or Path(__file__).resolve().parents[2])


def parse_arg():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--data", default="dataset/ball.yaml")
    parser.add_argument("--model", default="yolo26n.pt", help="poids de départ (COCO). Un nom seul est résolu dans training/out/")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20, help="arrêt si pas d'amélioration")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="ex. 0, cpu (défaut : auto)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="ball_yolo26n")
    parser.add_argument("--out", default="training/out")

    return parser.parse_args()


def resolve_model(model_arg, out_dir):
    """Place un poids de départ sans dossier (ex. yolo26n.pt) dans training/out/."""
    model = Path(model_arg)
    if model.is_absolute() or len(model.parts) > 1:
        return str(model)
    return str(out_dir / model)


def main():
    os.chdir(REPO_ROOT)

    arg = parse_arg()

    out_dir = Path(arg.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = (
        arg.device
        if arg.device is not None else
        (0 if torch.cuda.is_available() else "cpu")
    )

    print(f"Entraînement sur : {'GPU ' + torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'}")

    model_path = resolve_model(arg.model, out_dir)
    if not Path(model_path).exists():
        print(f"Poids de départ absent : téléchargement de {model_path}")
    model = YOLO(model_path)

    t0 = time.time()
    model.train(
        data=arg.data,
        imgsz=arg.imgsz,
        epochs=arg.epochs,
        patience=arg.patience,
        batch=arg.batch,
        device=device,
        workers=arg.workers,
        seed=arg.seed,
        deterministic=True,
        single_cls=True, # toute annotation = balle
        project=str(out_dir / "runs" / "train"),
        name=arg.name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    train_s = time.time() - t0

    best = Path(model.trainer.best)
    run_dir = best.parent.parent
    dst = out_dir / f"{arg.name}.pt"
    shutil.copy2(best, dst)

    # Validation finale sur le meilleur modèle
    m = YOLO(str(dst)).val(
        data=arg.data,
        imgsz=arg.imgsz,
        device=device,
        project=str(out_dir / "runs" / "val"),
        name=arg.name,
        exist_ok=True,
        plots=False,
        verbose=False
    )
    metrics = {
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
    }
    info = {
        "weights": str(dst),
        "train_time_s": round(train_s, 1),
        "metrics_val": metrics,
        "args": vars(arg),
        "device": str(device)
    }
    (out_dir / f"{arg.name}.json").write_text(json.dumps(info, indent=2))

    print("\nMétriques sur le jeu de validation :")
    for k, v in metrics.items():
        print(f"  {k:>9} : {v:.3f}")
    print(f"\nModèle : {dst}")
    print(f"Courbes et exemples : {run_dir}")
    print(
        "Rappel : ces chiffres sont mesurés sur la validation (dataset public), "
        "pas sur ton jeu de test pris avec la caméra de la plateforme."
    )


if __name__ == "__main__":
    main()
