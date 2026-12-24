# Benchmarking - Détection de balle de tennis

Benchmark de plateformes edge pour déployer un modèle **YOLO26n** de détection de
balle de tennis sur une caméra alimentée par batterie, avec des exigences de
réactivité, d'autonomie et de qualité de détection.

Le protocole complet (exigences, métriques, phases de mesure, analyse et rapport)
est décrit dans [`docs/protocol.md`](docs/protocol.md).

## Plateformes comparées

| Plateforme                              | Format(s) visé(s)              | Inférence | Runtime                                   |
|-----------------------------------------|--------------------------------|-----------|-------------------------------------------|
| Raspberry Pi 4                          | FP32, INT8 (FP16 si supporté)  | CPU       | ONNX Runtime (`XNNPACKExecutionProvider`) |
| Raspberry Pi 5                          | FP32, INT8 (FP16 si supporté)  | CPU       | ONNX Runtime (`XNNPACKExecutionProvider`) |
| Jetson Orin Nano 4 Go (reComputer J401) | FP16, INT8 (FP32 en référence) | GPU       | TensorRT                                  |

## Exigences principales

| Exigence                           | Valeur                          | Type                    |
|------------------------------------|---------------------------------|-------------------------|
| Réactivité bout en bout (p95)      | ≤ 500 ms (objectif : ≤ 200 ms)  | Éliminatoire / Objectif |
| Autonomie sur LiPo 11,1 V 1800 mAh | ≥ 20 min (marge visée : 25 min) | Éliminatoire            |
| Stabilité thermique à 40 °C        | throttling < 85 %               | Objectif                |
| Recall à 0,5–2 m                   | ≥ 80 %                          | Éliminatoire            |

Les configurations qui passent ces éliminatoires sont classées par énergie par image
(mJ/image), marge de latence, FPS soutenu, robustesse de la qualité après
quantification et complexité de mise en œuvre. Voir
[`docs/protocol.md`](docs/protocol.md) pour les détails.

## Structure du dépôt

| Chemin                               | Rôle                                                                                                                    |
|--------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| [`dataset/`](dataset/)               | Jeu de données YOLO (150 images, 1 classe `ball`), prêt pour Ultralytics. Voir [`dataset/README.md`](dataset/README.md) |
| [`training/`](training/)             | Fine-tuning de YOLO26n sur le dataset. Voir [`training/README.md`](training/README.md)                                  |
| [`raspberry_pi_4/`](raspberry_pi_4/) | Code et résultats de benchmark pour la Raspberry Pi 4                                                                   |
| [`raspberry_pi_5/`](raspberry_pi_5/) | Code et résultats de benchmark pour la Raspberry Pi 5                                                                   |
| [`jetson_orin/`](jetson_orin/)       | Code et résultats de benchmark pour la Jetson Orin Nano                                                                 |
| [`docs/`](docs/)                     | Protocole, rapport final (Typst) et documentation. Voir [`docs/README.md`](docs/README.md)                              |

Chaque dossier de plateforme contient :

- `benchmark.sh` : point d'entrée qui crée/réutilise un environnement Python local
  puis lance le benchmark
- `benchmarking/` : dépendances (`pyproject.toml`) et code du benchmark
  (`src/main.py`, avec `setup()`, `warmup()`, `benchmark()`)
- `yolo26n/` : modèle affiné, exports ONNX FP32 320/640 et métriques
- `results/` : résultats bruts des campagnes de benchmark

> [!NOTE]
> L'implémentation de `setup()`, `warmup()` et `benchmark()` dans les dossiers de
> plateforme est encore à compléter (`TODO`). Les exports quantifiés INT8 et les
> moteurs TensorRT ne sont pas encore présents.

## Démarrage rapide

### 1. Entraîner / affiner le modèle

Prérequis : Python ≥ 3.13.

```sh
./training/run.sh

# Test rapide
./training/run.sh --epochs 3 --imgsz 320
```

Le script crée un venv dans `training/.venv`, installe les dépendances déclarées
dans `training/pyproject.toml` et écrit les sorties dans `training/out/`
(poids, métriques JSON, courbes). Sans GPU NVIDIA, l'entraînement tourne sur CPU
et peut être lent.

> [!IMPORTANT]
> Les jeux de calibration INT8 et de test proviennent de nos propres images (caméra
> de la plateforme), jamais du dataset public. Ils ne doivent pas recouper le jeu
> d'entraînement. Le modèle est entraîné sur des images prétraitées avec le même
> filtre que celui utilisé au déploiement (voir le protocole).

### 2. Lancer le benchmark sur une plateforme

Sur la plateforme cible (voir le README de chaque dossier pour les prérequis
spécifiques : gouverneur CPU, mode d'alimentation Jetson, etc.) :

```sh
./raspberry_pi_4/benchmark.sh
./raspberry_pi_5/benchmark.sh
# ou
./jetson_orin/benchmark.sh
```

Le benchmark suit le protocole : préchauffage jusqu'à stabilisation, puis mesure
de la latence par phase, du débit, de la qualité et de l'énergie sur une séquence
rejouée à l'identique. Les résultats bruts sont archivés dans le dossier
`results/` de la plateforme.

## Documentation

- [`docs/protocol.md`](docs/protocol.md) : protocole de benchmarking complet
- [`docs/README.md`](docs/README.md) : documentation et mise en place de Typst
- [`docs/final-report/main.typ`](docs/final-report/main.typ) : rapport final (en cours de rédaction)
- [`dataset/README.md`](dataset/README.md) : source, contenu et production du dataset
- [`training/README.md`](training/README.md) : entraînement du modèle
- README de chaque plateforme — prérequis et spécificités locales

## Contributeurs

- Patrick Bizot
- Alexandre Larguech
- Gabriel Loirat
- Dorian Reynier
