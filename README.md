# PNS_EdgeComputing_Benchmarking_Gr3

Détection de balle et suite complète de benchmarking Edge AI pour **Raspberry Pi 4**, **Raspberry Pi 5 (+ Hailo-8L/8)** et **NVIDIA Jetson Orin**.

Le protocole scientifique complet en 8 étapes (**Goal, Workload, Variables, Metrics, Setup, Measure, Analyze, Report**) est détaillé dans [`benchmark/BENCHMARK_PROTOCOL.md`](benchmark/BENCHMARK_PROTOCOL.md).

---

## Architecture du dépôt

### Racine (scripts de détection d'origine)
| Fichier | Rôle |
|---|---|
| [`detect_ball.py`](detect_ball.py) | Script de détection d'origine (prétraitement invariant + backends Ultralytics/ONNX/Hailo) |
| [`check_preprocess.py`](check_preprocess.py) | Vérifie la parité stricte du prétraitement/décodage avec `YOLO.predict()` |
| [`requirements.txt`](requirements.txt) | Dépendances Python communes |

### Dossier [`benchmark/`](benchmark/) (suite complète de benchmark)
| Fichier | Rôle |
|---|---|
| [`benchmark/BENCHMARK_PROTOCOL.md`](benchmark/BENCHMARK_PROTOCOL.md) | Protocole complet en 8 étapes (exigences CPS, métriques, énergie, parallélisation, abaques) |
| [`benchmark/detect_ball_bench.py`](benchmark/detect_ball_bench.py) | Version étendue pour le benchmark (mode `--pipelined`, télémétrie multi-cibles, `--log-power`, `--save-preds`) |
| [`benchmark/hardware_monitor.py`](benchmark/hardware_monitor.py) | Auto-détection cible (`rpi4`, `rpi5`, `rpi5_hailo`, `jetson_orin`), températures, fréquences, `vcgencmd` |
| [`benchmark/power_logger.py`](benchmark/power_logger.py) | Mesure `P_idle` ($\ge 60\text{ s}$), rails INA3221 Orin / hwmon, import wattmètre CSV externe et calcul $E_{\text{inf}}$ |
| [`benchmark/op_coverage.py`](benchmark/op_coverage.py) | Couverture opérateurs et détection des fallbacks CPU (ORT profiling, TensorRT, Hailo HEF) |
| [`benchmark/eval_accuracy.py`](benchmark/eval_accuracy.py) | Calcul sur cible de `Recall`, `Precision`, `mAP@50`, `mAP@50-95`, Recall par distance et $\Delta$ vs FP32 |
| [`benchmark/generate_test_media.py`](benchmark/generate_test_media.py) | Génération reproductible de scènes (`0_ball`, `1_ball` 0,5 m/s, `100_balls`, `test_dist`, `calib` disjoint) |
| [`benchmark/export_models.py`](benchmark/export_models.py) | Export/compilation vers ONNX (FP32/INT8), NCNN et TensorRT `.engine` (FP32/FP16/INT8) |
| [`benchmark/run_benchmark.py`](benchmark/run_benchmark.py) | Orchestrateur randomisé multi-configurations (5 répétitions, cooldown, accuracy + perf + énergie) |
| [`benchmark/analyze_benchmark.py`](benchmark/analyze_benchmark.py) | Agrégation médiane/IQR, filtrage faisabilité, front de Pareto et génération des 7 abaques PNG |
| [`benchmark/setup_platform.sh`](benchmark/setup_platform.sh) | Préparation reproductible par cible (gouverneurs RPi, `nvpmodel` / `jetson_clocks`, arrêt services) |
| [`benchmark/configs/benchmark_matrix.json`](benchmark/configs/benchmark_matrix.json) | Matrice de configurations pour RPi 4, RPi 5 (+ Hailo) et Jetson Orin |

---

## Démarrage rapide (depuis la racine du dépôt)

### 1. Préparer les données et vérifier le prétraitement
```bash
python3 benchmark/generate_test_media.py --out-root datasets --duration 15
python3 check_preprocess.py --model yolo26n.pt --image datasets/test_dist/images/d1.00m_000.jpg --imgsz 320
```

### 2. Exporter / compiler les modèles selon la plateforme
- **Sur Raspberry Pi 4 / Pi 5 :**
```bash
python3 benchmark/export_models.py --weights yolo26n.pt --imgsz 320 640 --formats onnx onnx_int8 ncnn --calib-dir datasets/calib/images
```
- **Sur NVIDIA Jetson Orin :**
```bash
python3 benchmark/export_models.py --weights yolo26n.pt --imgsz 320 640 --formats onnx engine_fp32 engine_fp16 engine_int8 --calib-yaml data_calib.yaml
```
- **Sur Raspberry Pi 5 + Hailo :** compiler les `.hef` sur PC hôte x86_64 via Hailo Dataflow Compiler (`hailomz compile ... --calib-path datasets/calib/images`) puis copier `models/yolo26n_320_int8.hef` et `models/yolo26n_640_int8.hef` sur la Pi 5.

### 3. Configurer la cible avant mesure
```bash
# Raspberry Pi 4 / Pi 5
sudo bash benchmark/setup_platform.sh performance

# NVIDIA Jetson Orin (ex: mode MAXN / 15W + horloges fixées)
sudo bash benchmark/setup_platform.sh 0 --jetson-clocks
```

### 4. Audit opérateurs & Lancement du benchmark
```bash
python3 benchmark/op_coverage.py --backend onnx --model models/yolo26n_320_fp32.onnx --imgsz 320
python3 benchmark/run_benchmark.py --config benchmark/configs/benchmark_matrix.json --reps 5 --duration 60 --idle-duration 60
```
*(Si vous utilisez un wattmètre USB-C externe sur RPi 4 / RPi 5, passez `--p-idle <watts>`, puis alignez la trace CSV externe avec `python3 benchmark/power_logger.py integrate --power <wattmetre.csv> --meta <run.meta.json> --idle <P_idle>`.)*

### 5. Analyser et tracer les abaques + front de Pareto
```bash
python3 benchmark/analyze_benchmark.py --results results/rpi4_* results/rpi5_* results/jetson_orin_* --out-dir report_analysis
```
Les tableaux (`summary.csv`, `summary.md`) et les 7 graphiques (`abaque1_latency_cdf.png` ... `abaque7_pareto_front.png`) sont générés dans `report_analysis/`.
