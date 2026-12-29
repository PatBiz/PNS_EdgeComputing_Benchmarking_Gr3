# Benchmark — vue d'ensemble

Tout le dispositif de benchmark est regroupé sous `benchmark/` :

```text
benchmark/
├── campaigns/
│   ├── raspberry_pi_4/config.toml
│   ├── raspberry_pi_5/config.toml
│   └── jetson_orin/config.toml
├── orchestrator/        # hôte : plan, transport, collecte, analyse
├── runner/              # cible : préflight, warmup, mesure, télémétrie
│   ├── src/benchmark_runner/
│   │   ├── common/
│   │   ├── raspberry_pi_4/
│   │   ├── raspberry_pi_5/
│   │   └── jetson_orin/
│   └── models/ball_yolo26n/
├── to_benchmark/        # processus benchmarké (mesures t1 → t4)
├── result/              # résultats rapatriés côté hôte
├── run.sh               # point d'entrée unique
└── .gitignore
```

Les quatre couches ont des responsabilités strictement séparées :

1. **Campagne** (`campaigns/<plateforme>/config.toml`) : fichier TOML unique
   décrivant la cible, les variantes de modèle, le prétraitement et les
   paramètres d'exécution. Aucun `targets.json` séparé : la cible est lue dans le
   TOML.
2. **Orchestrateur** (`orchestrator/`) : exécuté sur l'hôte. Il valide la
   campagne, écrit le plan déterministe, synchronise les sources/modèles requis,
   lance le runner sur la cible et collecte les résultats. Il n'installe rien et
   ne crée aucun environnement.
3. **Runner** (`runner/`) : exécuté sur la cible dans son propre venv. Il fait le
   préflight matériel, applique la politique d'alimentation (gouverneur CPU ou
   `nvpmodel`/`jetson_clocks`), gère le warmup et la télémétrie, et lance le
   processus benchmarké via `benchmark/to_benchmark/.venv`. Il n'importe jamais
   `to_benchmark`.
4. **Programme benchmarké** (`to_benchmark/`) : exécuté dans un venv séparé. Il
   réalise le prétraitement, l'inférence, le décodage et le post-processing
   (distance horizontale, confirmation, alerte) et prend lui-même les mesures
   `t1 → t4`. Seuls le contrôle du run et le résultat traversent la frontière
   entre processus.

## Lancer une campagne

Le point d'entrée unique est `benchmark/run.sh` :

```sh
# Plan seul, sans connexion à la cible ni préparation des venvs cible
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --dry-run

# Campagne complète (cible SSH déclarée dans le TOML)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml

# Campagne locale (développement / validation de bout en bout)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --local
```

`--campaign` est obligatoire. Un fichier absent, illisible, un TOML invalide
ou un schéma incorrect produit une erreur explicite **avant** toute création de
venv ou connexion SSH.

Les options complémentaires de l'orchestrateur sont transmises :
`--dry-run`, `--local`, `--replan`, `--campaign-id`, `--results-root`,
`--force`, `--p-idle`, `--repo-root`.

### Environnements et extras

`benchmark/run.sh` est l'unique responsable de la création et de la réparation
des trois environnements :

| Environnement | Emplacement | Rôle |
|---|---|---|
| Orchestrateur | `benchmark/orchestrator/.venv` (hôte) | `benchmark_orchestrator`, bibliothèque standard |
| Runner | `benchmark/runner/.venv` (cible) | `benchmark_runner` + extras requis |
| Programme benchmarké | `benchmark/to_benchmark/.venv` (cible) | `to_benchmark` + extras requis |

Chaque venv porte une empreinte SHA-256 (pyproject concerné, version Python et
extras résolus) dans `.project-stamp`. Seul un venv dont l'empreinte change est
reconstruit. Les extras sont déduits de la campagne :

- `onnx` si une variante utilise le backend `onnx` ;
- `ultralytics` si une variante utilise ce backend ;
- `tensorrt` uniquement si une variante Jetson utilise le backend `tensorrt` ;
- `mqtt` côté `to_benchmark` uniquement si `alert.mode = "mqtt"`.

Ainsi une campagne Raspberry Pi n'installe jamais TensorRT/CUDA, et une
campagne Jetson sans variante TensorRT n'installe pas TensorRT. En transport
`ssh`, les venvs cible sont créés sur la cible ; en transport `local`, les trois
venvs sont sur la machine courante. Avec `--dry-run`, seules la validation de la
campagne et la préparation du venv hôte sont effectuées.

## Configuration d'une campagne

Exemple de squelette (voir les trois fichiers fournis pour la matrice complète) :

```toml
schema_version = 1
name = "reference"
source_dir = "dataset/images/val"
repetitions = 5
seed = 42

[target]
name = "raspberry_pi_5"
transport = "ssh"              # "ssh" | "local"
host = "raspberrypi5.local"
user = "pi"
port = 22
remote_dir = "/home/pi/Benchmarking_Gr3"

[run]
duration_s = 600.0
warmup_min_iters = 50
warmup_max_s = 90.0
warmup_require_60s_stable = true
execution_mode = "sequential"

[platform]
governor = "performance"       # Raspberry Pi ; Jetson : power_mode / jetson_clocks

[program.defaults.preprocess]
grayscale = false
filter = "none"
color_order = "rgb"

[[variants]]
id = "yolo26n_onnx_fp32_320"
path = "models/ball_yolo26n/ball_yolo26n_320_fp32.onnx"
backend = "onnx"
precision = "fp32"
device = "cpu"
imgsz = 320
providers = ["XNNPACKExecutionProvider", "CPUExecutionProvider"]
threads = 4
```

Les chemins de modèles sont relatifs à `benchmark/runner/`. Les variantes sont
fusionnées avec `[program.defaults]` pour produire le `program` du `job.json`
consommé par le runner. Les exports INT8/FP16 ou moteurs `.engine` déclarés mais
absents ne sont pas retirés du plan.

### Jetson Orin / TensorRT

Prérequis sur la cible : JetPack avec TensorRT (`trtexec` si disponible),
`python3-libnvinfer` et PyTorch NVIDIA précompilé pour aarch64 (détails dans
`benchmark/runner/README.md`). Au préflight d'une variante `backend =
"tensorrt"`, le runner réutilise le `.engine` présent ou le génère
automatiquement depuis l'ONNX/le `.pt` de `models/ball_yolo26n/` (FP32/FP16),
hors mesures. Un moteur INT8 absent produit un run `not_feasible` motivé ; voir
`TODO.md` racine pour le support INT8 réel.

```sh
./benchmark/run.sh --campaign benchmark/campaigns/jetson_orin/config.toml --dry-run
./benchmark/run.sh --campaign benchmark/campaigns/jetson_orin/config.toml
```

## Résultats

Tous les résultats restent côté hôte, dans :

```text
benchmark/result/<cible>/<campagne>/
├── campaign_plan.json
├── campaign_summary.json
└── runs/<job_id>/
    ├── job.json
    ├── frames.csv
    ├── telemetry.csv
    ├── power.csv
    ├── predictions.jsonl
    ├── meta.json
    ├── result.json
    ├── summary.json
    └── runner.log
```

La campagne est reprenable : les runs terminés `ok` ou `not_feasible` sont
sautés, sauf avec `--force`. Voir
[`orchestrator/README.md`](orchestrator/README.md),
[`runner/README.md`](runner/README.md) et
[`to_benchmark/README.md`](to_benchmark/README.md) pour les détails.
