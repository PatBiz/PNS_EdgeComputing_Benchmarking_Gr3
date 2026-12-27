# Benchmarking - Détection de balle de tennis

Benchmark de plateformes edge pour déployer un modèle **YOLO26n** de détection de
balle de tennis sur une caméra alimentée par batterie, avec des exigences de
réactivité, d'autonomie et de qualité de détection.

Le protocole complet (exigences, métriques, phases de mesure, analyse et rapport)
est décrit dans [`docs/protocol.md`](docs/protocol.md).

## Plateformes comparées

| Plateforme                              | Format(s) visé(s)              | Inférence | Runtime                                   |
|-----------------------------------------|--------------------------------|-----------|-------------------------------------------|
| Raspberry Pi 4                          | FP32, INT8 (FP16 si supporté)  | CPU       | ONNX Runtime (`CPUExecutionProvider` / `XNNPACKExecutionProvider`) |
| Raspberry Pi 5                          | FP32, INT8 (FP16 si supporté)  | CPU       | ONNX Runtime (`CPUExecutionProvider` / `XNNPACKExecutionProvider`) |
| Jetson Orin Nano 4 Go (reComputer J401) | FP16, INT8 (FP32 en référence) | GPU       | TensorRT                                  |

Les Raspberry Pi sont **CPU uniquement** (pas de NPU, pas de Hailo). Le backend
Hailo est hors périmètre.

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

## Architecture du benchmark

Tout le benchmark est regroupé sous [`benchmark/`](benchmark/README.md), avec
quatre couches aux responsabilités séparées :

```text
.
├── benchmark/
│   ├── campaigns/             # un TOML par plateforme (cible + variantes + run)
│   │   ├── raspberry_pi_4/config.toml
│   │   ├── raspberry_pi_5/config.toml
│   │   └── jetson_orin/config.toml
│   ├── orchestrator/          # orchestrateur hôte (plan, SSH, collecte, analyse)
│   ├── runner/                # runners cible (socle commun + sous-modules plateforme)
│   │   └── models/ball_yolo26n/
│   ├── to_benchmark/          # programme benchmarké (mesures t1 → t4)
│   ├── result/                # résultats hôte : <cible>/<campagne>/
│   ├── run.sh                 # point d'entrée unique (validation + venvs)
│   └── README.md
├── dataset/                   # jeu YOLO (150 images, 1 classe `ball`)
├── training/                  # fine-tuning de YOLO26n
└── docs/                      # protocole et rapport final
```

1. **Campagnes** `benchmark/campaigns/<plateforme>/config.toml` : la cible
   (`[target]`), les paramètres d'exécution (`[run]`, `[platform]`), les valeurs
   par défaut du programme (`[program.defaults.*]`) et les variantes de modèle
   (`[[variants]]`).
2. **Orchestrateur hôte** [`benchmark/orchestrator/`](benchmark/orchestrator/README.md)
   (bibliothèque standard uniquement) : plan de campagne déterministe, transport
   SSH/rsync (ou local), reprise sans rejouer les runs terminés, validation et
   agrégation des résultats dans `benchmark/result/<cible>/<campagne>/`.
3. **Runner cible** [`benchmark/runner/`](benchmark/runner/README.md) : paquet
   unique `benchmark_runner` avec un socle `common` et des sous-modules
   `raspberry_pi_4`, `raspberry_pi_5`, `jetson_orin` (préflight, gouverneur ou
   `nvpmodel`, warmup, télémétrie, puissance). Il lance le processus benchmarké
   dans le venv séparé de `to_benchmark` et n'importe jamais ce dernier.
4. **Programme benchmarké** [`benchmark/to_benchmark/`](benchmark/to_benchmark/README.md) :
   prétraitement, détection et post-processing incluant la distance horizontale,
   la confirmation et l'alerte, avec mesures `t1 → t4` internes au processus. Le
   benchmark rejoue uniquement le jeu de validation `dataset/images/val/`
   préchargé en RAM, sans caméra réelle.

`benchmark/run.sh` est l'unique gestionnaire des environnements : il crée ou
répare `benchmark/orchestrator/.venv`, `benchmark/runner/.venv` et
`benchmark/to_benchmark/.venv` selon des empreintes SHA-256 (pyproject, version
Python, extras requis par la campagne). Les extras (`onnx`, `ultralytics`,
`tensorrt`, `mqtt`) ne sont installés que si la campagne les exige.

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
> d'entraînement. Les poids actuels sont entraînés sur des images **RGB brutes** ;
> le prétraitement par défaut des campagnes est donc RGB brut (`grayscale: false`,
> `filter: "none"`, `color_order: "rgb"`). Une variante filtrée (Laplacien) exige
> des poids entraînés sur ces images filtrées (voir le protocole).

### 2. Lancer une campagne de benchmark

Sur le PC hôte, adapter l'hôte SSH dans le TOML de la plateforme
(`benchmark/campaigns/<plateforme>/config.toml`) puis utiliser le point d'entrée
unique :

```sh
# Voir le plan sans exécuter ni préparer les venvs cible
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --dry-run

# Exécuter la campagne (une plateforme à la fois)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml

# Même campagne en local (développement / validation de bout en bout)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --local
```

Les résultats bruts et la synthèse (`campaign_summary.json`) sont écrits dans
`benchmark/result/<cible>/<campagne>/`. Voir le
[README du benchmark](benchmark/README.md) et celui de
[l'orchestrateur](benchmark/orchestrator/README.md) pour le détail des options
(`--local`, `--replan`, `--force`, `analyze`, `energy`).

Sur la cible, le runner peut aussi être appelé directement avec un `job.json` :

```sh
./benchmark/runner/.venv/bin/python -m benchmark_runner.raspberry_pi_5 \
  --job /chemin/job.json --out-dir /chemin/sortie
```

## Documentation

- [`docs/protocol.md`](docs/protocol.md) : protocole de benchmarking complet
- [`docs/README.md`](docs/README.md) : documentation et mise en place de Typst
- [`docs/final-report/main.typ`](docs/final-report/main.typ) : rapport final (en cours de rédaction)
- [`dataset/README.md`](dataset/README.md) : source, contenu et production du dataset
- [`training/README.md`](training/README.md) : entraînement du modèle
- [`benchmark/README.md`](benchmark/README.md) : vue d'ensemble et cycle d'une campagne
- [`benchmark/orchestrator/README.md`](benchmark/orchestrator/README.md) : orchestrateur hôte
- [`benchmark/runner/README.md`](benchmark/runner/README.md) : runners cible et spécificités plateformes
- [`benchmark/to_benchmark/README.md`](benchmark/to_benchmark/README.md) : programme benchmarké

## Contributeurs

- Patrick Bizot
- Alexandre Larguech
- Gabriel Loirat
- Dorian Reynier
