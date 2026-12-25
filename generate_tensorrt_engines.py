#!/usr/bin/env python3
"""
Génère les fichiers TensorRT .engine à partir du modèle YOLO.
À exécuter directement sur la Jetson Orin avec:
  python3 generate_tensorrt_engines.py
"""

from ultralytics import YOLO
import os

MODELS_DIR = "models"
PT_MODEL = os.path.join(MODELS_DIR, "ball_yolo26n.pt")

engines_to_generate = [
    {"imgsz": 320, "precision": "fp32", "output": "ball_yolo26n_320_fp32.engine"},
    {"imgsz": 320, "precision": "fp16", "output": "ball_yolo26n_320_fp16.engine"},
    {"imgsz": 640, "precision": "fp16", "output": "ball_yolo26n_640_fp16.engine"},
]

print("🚀 Génération des fichiers TensorRT .engine")
print(f"   Modèle source: {PT_MODEL}")
print()

if not os.path.exists(PT_MODEL):
    print(f"❌ Erreur: {PT_MODEL} non trouvé!")
    exit(1)

model = YOLO(PT_MODEL)

for i, config in enumerate(engines_to_generate, 1):
    imgsz = config["imgsz"]
    precision = config["precision"]
    output = os.path.join(MODELS_DIR, config["output"])

    print(f"[{i}/{len(engines_to_generate)}] Génération: {config['output']}")
    print(f"    Résolution: {imgsz}x{imgsz}")
    print(f"    Précision: {precision}")

    try:
        model.export(
            format="engine",
            imgsz=imgsz,
            device=0,  # GPU 0
            half=(precision == "fp16"),
            int8=False,
        )
        print(f"    ✅ Généré: {output}")
    except Exception as e:
        print(f"    ❌ Erreur: {e}")
        exit(1)

    print()

print("✅ Tous les fichiers .engine ont été générés!")
print(f"   Localisation: {MODELS_DIR}/")
print()
print("Tu peux maintenant lancer le benchmark TensorRT:")
print("   ./run_jetson_benchmark.sh")
print("   > Choix [1-4]: 3")
