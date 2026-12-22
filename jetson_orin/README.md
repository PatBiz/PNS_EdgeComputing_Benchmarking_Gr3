# NVIDIA Jetson Orin — Benchmarking

Benchmarking de la chaîne de perception YOLO26n (détection de balle de tennis) sur
NVIDIA Jetson Orin (Nano/NX), dans le cadre du
[protocole de benchmark](../docs/protocol.md).

L'objectif est de mesurer la latence par étage (`cap`, `pre`, `inf`, `post`), le débit,
la précision et l'énergie par inférence pour les modèles et résolutions comparés sur cette
plateforme.

## Contenu du dossier

| Chemin                        | Rôle                                                                                                    |
|-------------------------------|---------------------------------------------------------------------------------------------------------|
| `benchmark.sh`                | Point d'entrée : prépare/réutilise l'environnement Python puis lance le benchmark                       |
| `benchmarking/pyproject.toml` | Dépendances et métadonnées du projet de benchmark                                                       |
| `benchmarking/src/main.py`    | Logique `setup()` / `warmup()` / `benchmark()` de la plateforme                                         |
| `yolo26n/`                    | Modèle affiné (`ball_yolo26n.pt`), ses exports ONNX FP32 320/640 et ses métriques (`ball_yolo26n.json`) |
| `results/`                    | Résultats produits par les campagnes de benchmark                                                       |

> [!NOTE]
> La logique de `setup()`, `warmup()` et `benchmark()` dans `benchmarking/src/main.py`
> est encore à implémenter (`TODO`). Les moteurs TensorRT `.engine` (FP32/FP16/INT8) ne
> sont pas encore présents dans `yolo26n/`.

## Prérequis

- Python **>= 3.13** avec le module `venv` (`python3.13 -m venv`), en ARM64.
- Les dépendances déclarées dans `benchmarking/pyproject.toml` sont installées
  automatiquement dans un environnement virtuel local.
- Runtime d'inférence : TensorRT via un environnement JetPack fonctionnel (CUDA, cuDNN,
  TensorRT) ; pour ONNX Runtime sur GPU, utiliser un `onnxruntime-gpu` compilé pour JetPack
  sans écraser les paquets installés via le SDK NVIDIA.
- Mesures reproductibles sur la cible : profil de puissance choisi explicitement
  (`sudo nvpmodel -m <ID>`), fréquences fixées si nécessaire (`sudo jetson_clocks`),
  surveillance des rails INA3221 via sysfs et wattmètre externe pour le suivi de
  puissance.

## Lancer le benchmark

```sh
./benchmark.sh
```

Le script adapte le principe de `training/run.sh` :

1. il sélectionne un interpréteur Python compatible (`python3.13`, `python3.14`, puis
   `python3` s'il est >= 3.13 ; surchargeable avec `PYTHON=...`) ;
2. il calcule une empreinte SHA-256 de `benchmarking/pyproject.toml` concaténée à la version
   Python et la stocke dans `benchmarking/.venv/.project-stamp` ;
3. si le venv est absent ou si l'empreinte a changé, il le recrée et réinstalle le projet
   en mode éditable (`pip install -e benchmarking`) ; sinon il le réutilise directement ;
4. il exécute `benchmarking/src/main.py` avec les arguments fournis.

Les résultats sont à archiver dans `results/` (les fichiers bruts ne doivent pas être
filtrés a priori, conformément au protocole).
