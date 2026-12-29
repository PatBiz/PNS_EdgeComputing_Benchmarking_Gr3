# `benchmark_runner` — runner cible

Paquet unique `benchmark_runner` exécuté sur la cible dans
`benchmark/runner/.venv`. Il est découpé en un socle commun et un sous-module
par plateforme :

```text
benchmark/runner/
├── models/ball_yolo26n/          # poids ONNX FP32 320/640, .pt et métadonnées
├── src/benchmark_runner/
│   ├── common/
│   │   ├── cli.py                # CLI commune (--job, --out-dir, --pipelined)
│   │   ├── job.py                # lecture du contrat job.json
│   │   ├── loop.py               # warmup/mesure et lancement du worker to_benchmark
│   │   ├── platform.py           # interface d'adaptation et préflight générique
│   │   ├── power.py              # puissance locale sysfs
│   │   ├── results.py            # frames.csv, meta.json, result.json
│   │   ├── telemetry.py          # température, fréquences, throttling, RAM
│   │   └── warmup.py             # stabilisation (fenêtre 60 s)
│   ├── raspberry_pi_4/           # adaptateur Pi 4 + __main__
│   ├── raspberry_pi_5/           # adaptateur Pi 5 + __main__
│   └── jetson_orin/              # adaptateur Jetson Orin + __main__
├── pyproject.toml                # extras : onnx, ultralytics, tensorrt
└── README.md
```

Le paquet est installé en éditable par `benchmark/run.sh` avec les seuls extras
requis par la campagne. Le runner **n'importe pas `to_benchmark`** et ne partage
pas son venv : il exécute le processus benchmarké via
`benchmark/to_benchmark/.venv/bin/python -m to_benchmark.worker`.

## Invocation

Sur la cible (ou en local), depuis la racine du dépôt :

```sh
./benchmark/runner/.venv/bin/python -m benchmark_runner.raspberry_pi_5 \
    --job /chemin/job.json --out-dir /chemin/sortie
```

Options : `--job` et `--out-dir` (obligatoires), `--pipelined` (force le mode
pipelined, sinon `job.run.execution_mode`).

Le runner :

1. lit le `job.json` et fait le préflight de plateforme (cible attendue,
   architecture ARM64, backend disponible, providers ONNX, modules GPU) ;
   sur Jetson avec le backend `tensorrt`, si le moteur `.engine` attendu est
   absent, le préflight le génère depuis l'ONNX/le `.pt` présent dans
   `models/ball_yolo26n/` avant le warmup et donc hors des mesures ;
2. applique la politique d'alimentation demandée (`configure_power_mode`) ;
3. lance le worker `to_benchmark` dans son venv séparé ; les timestamps
   `t1 → t4`, le warmup, la télémétrie et l'écriture des mesures sont réalisés
   dans ce processus ;
4. restaure l'état d'alimentation modifiable et transmet le résultat
   (`result.json`, `frames.csv`, etc.).

## Spécificités par plateforme

- **Raspberry Pi 4 / 5** : CPU uniquement, sans NPU ni Hailo. Seul le backend
  `onnx` est accepté, avec `CPUExecutionProvider` ou
  `XNNPACKExecutionProvider`. Le préflight impose une architecture ARM64 et un
  modèle au préfixe correspondant. Le gouverneur cpufreq est fixé
  (`governor = "performance"` dans la campagne) puis restauré en fin de run.
- **Jetson Orin Nano 4 Go** : GPU via TensorRT (ou ONNX avec
  `CUDAExecutionProvider`). Le préflight vérifie `torch.cuda.is_available()` et
  la présence des modules Python requis. Les imports CUDA/TensorRT sont
  localisés dans `benchmark_runner.jetson_orin` et chargés à l'exécution. La
  campagne peut demander `power_mode` (`nvpmodel -m <mode>`) et
  `jetson_clocks` ; le mode `nvpmodel` est laissé en place (restauration
  manuelle documentée).

### Prérequis Jetson JetPack / TensorRT

- TensorRT installé via JetPack (`apt install tensorrt`), avec `trtexec` si
  disponible (`/usr/src/tensorrt/bin/trtexec` ou dans le `PATH`).
- Bindings Python TensorRT : `sudo apt install python3-libnvinfer`.
- PyTorch avec support GPU : utiliser la version NVIDIA précompilée pour
  JetPack/aarch64 (ne pas installer le paquet `torch` générique de PyPI, sans
  CUDA sur Jetson). Exemple pour JetPack 5.1.1 / Python 3.8 (Orin Nano) :

  ```sh
  wget https://developer.download.nvidia.cn/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
  pip install ./torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
  pip install torchvision==0.16.0 --no-deps
  python3 -c "import torch; print('GPU available:', torch.cuda.is_available())"
  ```

- Vérifier l'installation avec `torch.cuda.is_available() == True`.

### Génération automatique des moteurs TensorRT

Au préflight d'un job `backend = "tensorrt"` :

- si le `.engine` attendu existe déjà, il est réutilisé ;
- sinon il est généré dans `models/ball_yolo26n/` avec les noms attendus par
  la campagne (`ball_yolo26n_{320,640}_{fp32,fp16}.engine`) :
  - via `trtexec` depuis l'ONNX `ball_yolo26n_{imgsz}_fp32.onnx`
    (`--useCudaGraph`, `--useSpinWait`, `--fp16` si demandé) ;
  - ou en repli via l'export Ultralytics depuis `ball_yolo26n.pt` ;
- la génération se fait avant le warmup et les mesures `t1 → t4` ; son statut
  (`engine_generated`, source, méthode) est consigné dans `meta.json` ;
- en cas d'échec, le run est `not_feasible` avec un motif explicite ;
- les moteurs **INT8** ne sont pas générés automatiquement : voir `TODO.md` à
  la racine pour ce qu'il faut mettre en place. Un `.engine` INT8 déjà fourni
  est en revanche réutilisé.

Les capteurs et télémesures (température, fréquence, throttling, RAM) sont lus
via les interfaces génériques du socle commun (`telemetry.py`, `power.py`), avec
repli sur les chemins absents sans faire échouer le run.

## Modèles

- `models/ball_yolo26n/`: le modèle YOLO26n fine-tuné pour la reconnaissance de balle.

Les moteurs TensorRT `*.engine` sont générés sur la Jetson (automatiquement au
préflight si absents pour FP32/FP16) et ignorés par Git.
