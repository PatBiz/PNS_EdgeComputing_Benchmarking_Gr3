# Protocole Complet de Benchmark Edge AI — Détection et Interception de Balle (IOT-CPS)

**Échéance finale :** 20 janvier 2027 (Rapport ≤ 15 pages ; Soutenance 15 min + 5 min de questions)  
**Cibles matérielles implémentées :** Raspberry Pi 4 (CPU), Raspberry Pi 5 (CPU / + Hailo-8L/8), NVIDIA Jetson Orin (Nano/NX)

---

## 1. GOAL — Objectifs, Exigences CPS et Contraintes Système

### 1.1 Objectif du système cyber-physique (CPS)
Concevoir, caractériser et sélectionner une chaîne de perception embarquée temps réel permettant à un robot mobile autonome de **détecter, localiser et intercepter une balle roulante** dans une arène intérieure, tout en respectant des contraintes strictes de **latence**, de **précision** et de **budget énergétique sur batterie**.

### 1.2 Exigences fonctionnelles (modèle cinématique et budget temps)
| Paramètre | Valeur cible / Plage | Justification / Calcul CPS |
|---|---|---|
| **Distance de détection utile** | $d \in [0{,}5\text{ m} \,;\, 2{,}0\text{ m}]$ | Zone d'acquisition caméra utile pour déclencher la trajectoire d'interception |
| **Vitesse maximale de la balle** | $v_{\text{balle}} \le 0{,}5\text{ m/s}$ (nominale) à $1{,}0\text{ m/s}$ (pire cas) | À $0{,}5\text{ m/s}$, la balle parcourt $2{,}0\text{ m}$ en $T_{\text{total}} = 4{,}0\text{ s}$ |
| **Temps d'interception alloué** | $T_{\text{interception}} = 4{,}0\text{ s}$ | Fenêtre temporelle avant sortie de zone utile (balle à $0{,}5\text{ m/s}$ sur $2{,}0\text{ m}$) |
| **Temps de trajet robot** | $T_{\text{robot}} \le 3{,}2\text{ s}$ (vitesse robot $\ge 0{,}65\text{ m/s}$ + accélération) | Dépend de la distance initiale et de la dynamique moteur/PID |
| **Marge commande + actionnement** | $T_{\text{ctrl}} + T_{\text{act}} \le 0{,}6\text{ s}$ (incluant filtrage Kalman et planification) | Tolérance de régulation en boucle fermée |
| **Budget alloué à la perception** | **$T_{\text{detect}} < 200\text{ ms}$** (critère $p_{95} < 200\text{ ms}$) | Garantit $\ge 5\text{ Hz}$ effectifs (cible idéale $\ge 15\text{–}30\text{ FPS}$ pour le suivi de trajectoire) |

> **Règle de déplacement pendant la latence de détection :** pour $L_{\text{e2e}} = 200\text{ ms}$ et $v_{\text{balle}} = 0{,}5\text{ m/s}$, la balle se déplace de $\Delta x = 10\text{ cm}$ entre l'événement physique et la disponibilité de la détection. Au-delà de $200\text{ ms}$, l'erreur de prédiction dégrade fortement l'interception.

### 1.3 Exigences non fonctionnelles et budget énergétique
- **Latence de perception :** $L_{\text{pipeline}, p_{95}} < 200\text{ ms}$ (et latence bout-en-bout physique $L_{\text{e2e}, p_{95}} < 200\text{ ms}$).
- **Fiabilité de détection :** Rappel $\ge 90\%$ sur la plage $[0{,}5\text{ m} \,;\, 2{,}0\text{ m}]$ et $\text{mAP}_{50} \ge 0{,}85$ (avec perte $\Delta \text{mAP} \le 3\%$ par rapport à la référence FP32).
- **Stabilité temporelle :** taux de trames perdues $< 5\%$ en régime temps réel soutenu ($\ge 10\text{ min}$), absence de *thermal throttling* critique à $40\,^\circ\text{C}$.
- **Budget énergétique / batterie :**
  - Exemple de dimensionnement : batterie LiPo 3S $2200\text{ mAh}$ ($\approx 24{,}4\text{ Wh} = 87{,}8\text{ kJ}$) allouant au maximum **25 % au sous-système vision/IA** sur une session de 30 min, soit :
    $$P_{\text{vision, max}} \le \frac{0{,}25 \times 24{,}4\text{ Wh}}{0{,}5\text{ h}} \approx 12{,}2\text{ W}$$
  - Pour un robot alimenté sur batterie plus contrainte (ex. 5 W alloués à l'IA), le budget énergétique par cycle d'interception ($4\text{ s}$) est $\le 20\text{ J}$, soit $\le 330\text{ mJ/image}$ à $15\text{ FPS}$.
- **Sensibilité à la charge scène :** quantifier l'écart de latence (post-traitement / NMS) et de puissance entre une scène vide (**0 balle**) et une scène saturée (**100 balles**).

---

## 2. WORKLOAD — Modèles, Données et Scénarios

### 2.1 Modèles comparés et runtimes
| Famille de modèles | Variantes / Formats | Runtimes évalués | Remarques |
|---|---|---|---|
| **YOLO26n** (modèle principal) | `.pt`, `.onnx`, NCNN (`*_ncnn_model`), TensorRT (`.engine`), Hailo (`.hef`) | Ultralytics/PyTorch, ONNX Runtime, NCNN, TensorRT, HailoRT | 1 classe (`ball`) ; sortie end-to-end ou one-to-many |
| **YOLOv8n / YOLOv11n** (comparatif) | `.onnx`, `.engine` | ONNX Runtime, TensorRT | Référence d'architecture avec NMS classique |
| **SSD-MobileNetV2 / MobileNetV2** | `.onnx`, TFLite/TVM | ONNX Runtime, Apache TVM (optionnel) | Comparaison architecturale anchor-based vs anchor-free |

*Note sur la compilation / plateformes :* ONNX Runtime (`CPUExecutionProvider`, `CUDAExecutionProvider`, `TensorrtExecutionProvider`), Ultralytics AutoBackend (PyTorch, NCNN, TensorRT), Hailo Dataflow Compiler -> `.hef` (`HailoRT`), et extensibilité vers Apache TVM / microTVM (pour cibles MCU type NXP FRDM-MCXN947 si intégrées ultérieurement).

*Runtime principal sur Raspberry Pi 4 / 5 (CPU) :* **ONNX Runtime** (`CPUExecutionProvider`), en FP32 et en INT8 (QDQ statique). NCNN n'est conservé qu'en comparaison optionnelle (export avec `--formats ncnn`). Tous les exports partent du modèle affiné `models/ball_yolo26n.pt`.

### 2.2 Gestion rigoureuse des jeux de données
1. **Jeu d'entraînement (`train` / `val`)** : images réelles de la balle entre $0{,}5\text{ m}$ et $2{,}0\text{ m}$, multi-éclairages (naturel, néon, ombre) et multi-fonds.
2. **Jeu de calibration (`calib`) — STRICTEMENT DISJOINT du jeu de test** : 100 à 300 images représentatives servant exclusivement à la calibration de la quantification **INT8** (TensorRT PTQ / Hailo DFC). **Règle impérative :** aucune image de `test` ne doit apparaître dans `calib`, sous peine de surestimer la précision sur cible.
3. **Jeu de test (`test`)** :
   - **Flux vidéo enregistré identique** (`1080p` ou `720p` H.264/MP4, 30 FPS) rejoué à l'identique sur Raspberry Pi 4, Raspberry Pi 5 (+ Hailo) et Jetson Orin pour éliminer toute variabilité optique/scène.
   - **Jeu d'images annotées par tranche de distance** (`0.5m`, `1.0m`, `1.5m`, `2.0m`) au format YOLO/COCO pour le calcul exact de `Recall`, `Precision`, `mAP@50`, `mAP@50-95`.
   - **Scènes de charge contrastées** :
     - **Scénario `0_ball`** : arène vide (0 détection attendue, mesure le plancher énergétique et la charge hors-NMS).
     - **Scénario `1_ball`** : 1 balle mobile ($0{,}5\text{ m/s}$, distance $0{,}5\text{–}2{,}0\text{ m}$).
     - **Scénario `100_balls`** : 100 balles simultanées (stress du décodage, du tri de scores et du NMS sur CPU/GPU, impact sur puissance et latence $p_{99}$).
4. **Caméra en direct (`picam` / USB `0`)** : utilisée **uniquement** pour mesurer l'étape capteur (latence d'acquisition V4L2/libcamera) et la latence physique de bout en bout (repère lumineux LED ou horloge écran filmée).

### 2.3 Prétraitement invariant multi-plateformes
Le prétraitement est figé dans `detect_ball.py` et `benchmark/detect_ball_bench.py` (option `--preproc rgb`, valeur par défaut ; vérifié par `check_preprocess.py`) et consigné dans `<out>.meta.json` :
1. **Redimensionnement :** `letterbox` conservant le ratio d'aspect (`cv2.INTER_LINEAR`), padding centré gris `(114, 114, 114)` jusqu'à `imgsz × imgsz`.
2. **Conversion colorimétrique :** `BGR -> RGB`.
3. **Normalisation & layout :**
   - Backends flottants (CPU/GPU/ONNX/TRT/NCNN) : `/ 255.0` $\to$ `float32 [0, 1]`, tenseur `NCHW (1, 3, H, W)`.
   - Backend Hailo (`.hef`) : `uint8` brut, tenseur `NHWC (1, H, W, 3)` (normalisation intégrée au graphe `.hef`).

*Variante `--preproc edge`* (niveaux de gris → passe-haut Laplacien → 3 canaux) : conservée pour mémoire, **non utilisée** — elle n'est valide qu'avec un modèle entraîné sur images filtrées, ce qui n'est pas le cas de `ball_yolo26n`.

*Distance de la balle* (post-processing, avant t3) : `postprocessing.py`, modèle sténopé `Z = f · D / d` (D = 6,7 cm), focale `f` calibrée à 0,5 / 1 / 2 m (`camera.json`, option `--camera`) ; à défaut, valeurs de la Pi Camera v2 (IMX219, 3,04 mm / 1,12 µm → f ≈ 2714 px à 3280 px de large, mise à l'échelle selon la résolution). Colonnes CSV : `depth_m`, `range_m`, `azimuth_deg`, `range_smooth_m`, `ball_truncated`.

---

## 3. VARIABLES — Plan d'Expérience

### 3.1 Variables fixées (contrôlées)
- Prétraitement (`letterbox` + `INTER_LINEAR` + `RGB`), seuils `conf = 0.25`, `iou = 0.50`.
- Datasets rejoués (`0_ball`, `1_ball`, `100_balls`, `test_dist`).
- Nombre de répétitions : **$R = 5$ runs indépendants** par configuration (ordre randomisé entre plateformes/configs).
- Warm-up : $50$ inférences non loguées avant démarrage de l'horloge de mesure.
- Durée de mesure : $60\text{ s}$ à vide (`P_idle`), puis $\ge 60\text{ s}$ (et $\ge 10\text{ min}$ pour les tests de stabilité thermique à $40\,^\circ\text{C}$).
- Boîtier, câbles USB-C / alimentation, port USB 3 et refroidissement (passif vs ventilateur actif documenté).

### 3.2 Variables variées (facteurs étudiés)
| Variable | Niveaux testés |
|---|---|
| **Plateforme matérielle** | `rpi4` (BCM2711, Cortex-A72), `rpi5` (BCM2712, Cortex-A76), `rpi5_hailo` (Pi 5 + Hailo-8L/8), `jetson_orin` (Orin Nano/NX) |
| **Modèle** | `yolo26n`, `yolov8n`, `ssd_mobilenet_v2` |
| **Résolution d'entrée (`imgsz`)** | `320` ($320 \times 320$), `640` ($640 \times 640$) |
| **Précision / Quantification** | `FP32`, `FP16` (Orin/ONNX GPU), `INT8` (Orin TRT PTQ, Hailo HEF, ONNX QDQ) + option *pruning* |
| **Runtime / Compilation** | `onnx` (ORT CPU, principal sur RPi ; CUDA/TRT sur Orin), `ultralytics` (.engine TensorRT ; .ncnn en option), `hailo` (HailoRT) |
| **Mode d'exécution pipeline** | `sequential` (mono-thread bloquant) vs `pipelined` (capture+pre // infer // post en threads parallèles) |
| **Mode d'alimentation / Governor** | RPi : `ondemand` vs `performance` ; Jetson Orin : `nvpmodel` (ex. 7W / 15W / MAXN) + `jetson_clocks` |
| **Charge scène** | `0_ball` vs `1_ball` vs `100_balls` |
| **Température ambiante** | Nominale ($\approx 20\,^\circ\text{C}$) vs chaude ($40\,^\circ\text{C}$ en enceinte / flux contrôlé) |

### 3.3 Variables mesurées (réponses)
Toutes les métriques temporelles, énergétiques, matérielles et de précision définies à la Section 4.

---

## 4. METRICS — Définitions Exactes et Horodatage

Chaque latence est définie par une **paire explicite d'horodates monotones** (`time.perf_counter_ns()`) :

| Métrique | Définition exacte (timestamps) | Unité |
|---|---|---|
| **Temps d'acquisition (`cap_ms`)** | $t_{\text{cap\_end}} - t_{\text{cap\_start}}$ | ms |
| **Temps de prétraitement (`pre_ms`)** | $t_{\text{pre\_end}} - t_{\text{cap\_end}}$ (letterbox + RGB + norm/transpose) | ms |
| **Temps d'inférence (`inf_ms`)** | $t_{\text{inf\_end}} - t_{\text{inf\_start}}$ (inclut transfert H2D/D2H + `cuda.synchronize()`) | ms |
| **Temps de post-traitement (`post_ms`)** | $t_{\text{post\_end}} - t_{\text{inf\_end}}$ (décodage + NMS + unletterbox) | ms |
| **Latence du pipeline (`pipeline_ms`)** | $t_{\text{post\_end}} - t_{\text{cap\_end}}$ (temps de traitement d'une image déjà acquise) | ms |
| **Latence totale frame (`frame_total_ms`)** | $t_{\text{post\_end}} - t_{\text{cap\_start}}$ (acquisition incluse) | ms |
| **Latence bout-en-bout physique (`e2e_ms`)** | $t_{\text{decision}} - t_{\text{event\_physique}}$ (via LED / horloge filmée en caméra live) | ms |
| **Percentiles & distribution** | $p_{50}$, $p_{95}$, $p_{99}$, IQR, histogramme & CDF empirique sur l'ensemble des frames post-warm-up | ms |
| **FPS soutenu (`throughput`)** | $N_{\text{frames}} / (t_{\text{fin}} - t_{\text{début}})$ en régime établi | img/s |
| **Trames perdues (`dropped_frames`)** | Compteur `--realtime` des images vidéo sautées car échéance dépassée (et % du total) | nb / % |
| **Temps de chargement / compilation** | `load_compile_ms` (chargement modèle + build/init session ORT/TRT/Hailo) + `warmup_ms` | ms |
| **Mémoire pic (`max_rss_mb`)** | `ru_maxrss` du processus + mémoire système disponible / VRAM Jetson | Mo |
| **Température & Throttling** | Température CPU/GPU/Hailo ($^\circ\text{C}$), fréquences courantes (MHz), flags `vcgencmd get_throttled` (RPi) / `tegrastats` (Orin) | $^\circ\text{C}$ / MHz / bool |
| **Puissance au repos (`P_idle`)** | Puissance moyenne mesurée sur $\ge 60\text{ s}$ avant exécution (OS idle, caméra/accélérateur prêts) | W |
| **Puissance moyenne & pic (`P_avg`, `P_peak`)** | Puissance moyenne et maximale mesurées sur $\ge 60\text{ s}$ en régime établi | W |
| **Énergie par inférence (`E_inf`)** | $$E_{\text{inf}} = \frac{\int_0^T \big(P(t) - P_{\text{idle}}\big)\,dt}{N}$$ | mJ / inf |
| **Énergie par résultat utile (`E_useful`)** | $\frac{\int_0^T (P(t) - P_{\text{idle}})\,dt}{N_{\text{utiles}}}$ où $N_{\text{utiles}}$ = trames détectées dans le budget $< 200\text{ ms}$ (ou vrais positifs TP sur jeu annoté) | mJ / dét |
| **Précision sur cible** | `Recall`, `Precision`, `F1`, `mAP@0.5`, `mAP@0.5:0.95`, Recall par distance ($0{,}5\text{–}2{,}0\text{ m}$) | % |
| **Écart vs FP32 (`delta_fp32`)** | $\Delta \text{mAP} = \text{mAP}_{\text{quant}} - \text{mAP}_{\text{FP32}}$ et $\Delta \text{Recall}$ | pts |
| **Couverture opérateurs & fallbacks** | % de nœuds exécutés sur accélérateur (GPU/NPU) vs CPU fallbacks (`CPUExecutionProvider`) | % / liste |

---

## 5. SETUP — Préparation Matérielle et Reproductibilité

### 5.1 Mesure de puissance (double modalité)
1. **Référence externe (obligatoire pour comparaison inter-plateformes équitable) :** wattmètre USB-C / DC-Jack inline (ex. FNIRSI FNB58 / Power-Z / INA226 externe sur câble d'alim) enregistrant un CSV horodaté `(timestamp_unix_ns, voltage_v, current_a, power_w)`.
2. **Capteurs internes (complément haute fréquence sur Jetson Orin) :** lecture directe des rails **INA3221** via sysfs (`/sys/bus/i2c/drivers/ina3221/.../hwmon/hwmon*/in*_input`, `curr*_input`) permettant d'isoler `VDD_IN` (total module), `VDD_CPU_GPU_CV` et `VDD_SOC`.
3. **Alignement temporel :** `detect_ball.py` écrit `t0_perf_counter_ns` et `t0_unix_ns` dans `.meta.json`. Tout échantillon de puissance externe est aligné par $t_{\text{perf}} = t_{0,\text{perf}} + (t_{\text{unix}} - t_{0,\text{unix}})$.

### 5.2 Standardisation des 3 cibles (via `setup_platform.sh`)
- **Commun :** même alimentation certifiée, mêmes câbles, même port USB 3, arrêt des services inutiles (`bluetooth`, `cups`, indexation, interface graphique désactivée si headless). Désactiver `--show` pendant les mesures.
- **Raspberry Pi 4 & Pi 5 :**
  - Fixer le gouverneur CPU : `cpufreq-set -g performance` (ou `ondemand` pour comparaison).
  - Vérifier l'absence de sous-tension initiale (`vcgencmd get_throttled == 0x0`).
  - Sur **Pi 5 + Hailo** : vérifier PCIe Gen3 (`dtparam=pciex1_gen=3`) et `hailortcli fw-control identify`.
- **NVIDIA Jetson Orin :**
  - Sélectionner explicitement le profil `nvpmodel -m <ID>` (ex. `7W`, `15W`, `MAXN`).
  - Activer `sudo jetson_clocks` pour fixer les fréquences lors des tests sans DVFS dynamique, ou le désactiver pour tester le mode dynamique.

---

## 6. MEASURE — Protocole d'Exécution

1. **Vérification pré-vol :** exécuter `check_preprocess.py` sur chaque cible pour prouver l'équivalence stricte ($\le 1\text{–}2\text{ px}$) du prétraitement/décodage.
2. **Audit des opérateurs :** exécuter `op_coverage.py` pour lister les opérateurs et vérifier l'absence de CPU fallback inattendu (ex. sur ORT CUDA/TRT ou Hailo).
3. **Mesure `P_idle` ($\ge 60\text{ s}$) :** plateforme allumée, services arrêtés, modèle non actif (ou session prête au repos), enregistrement continu de la puissance.
4. **Exécution des runs (`run_benchmark.py`) :**
   - Ordre des configurations **randomisé** (`seed` consignée) pour neutraliser la dérive thermique.
   - Par configuration : **5 répétitions** ; chaque répétition effectue `50` inférences de warm-up puis mesure $\ge 60\text{ s}$ (ou $\ge 600\text{ s}$ pour l'essai de throttling thermique à $40\,^\circ\text{C}$).
   - Pause de refroidissement entre runs si $T_{\text{soc}} > T_{\text{repos}} + 3\,^\circ\text{C}$.
   - **Test séquentiel vs parallélisé :** exécuter chaque config nominale sans `--pipelined` puis avec `--pipelined` afin de quantifier le gain de débit (FPS), le surcoût mémoire/CPU et l'effet sur la latence unitaire.
   - **Test 0 balle vs 100 balles :** exécuter `0_ball` puis `100_balls` pour isoler l'impact du post-traitement/NMS sur le temps et l'énergie.
5. **Mesure capteur & latence E2E physique :**
   - Caméra live (`picam` / webcam USB) filmant un afficheur haute fréquence / LED déclenchée à $t_{\text{trig}}$ ; comparaison avec $t_{\text{post\_end}}$ lorsqu'une détection apparaît dans le CSV.
6. **Archivage brut :** conserver tous les `.csv` (trames), `.meta.json`, `.power.csv` et `.eval.json` sans filtrage a priori des outliers.

---

## 7. ANALYZE — Traitement Statistique, Abaques et Front de Pareto

Effectué automatiquement par `analyze_benchmark.py` :
1. **Agrégation robuste (5 répétitions) :** médiane et écart interquartile (**IQR**) de `p50`, `p95`, `p99`, `FPS`, `P_avg`, `E_inf`, `E_useful`.
2. **Filtrage de faisabilité :** rejeter toute configuration ne respectant pas :
   - Latence $p_{95} < 200\text{ ms}$
   - Rappel $\ge 90\%$ (ou $\Delta \text{mAP} \le 3\%$ vs FP32)
   - Taux de frames perdues $< 5\%$
3. **Abaques de décision produits :**
   - **Abaque 1 — Distribution de latence :** CDF empirique + boîtes à moustaches (`pipeline_ms` et détail par étage `cap`/`pre`/`inf`/`post`).
   - **Abaque 2 — Latence $p_{95}$ vs Résolution (`320` / `640`)** avec ligne rouge critique à **$200\text{ ms}$**.
   - **Abaque 3 — Recall / mAP vs Distance ($0{,}5\text{–}2{,}0\text{ m}$)** : une courbe par plateforme/résolution/précision.
   - **Abaque 4 — Stabilité thermique à $40\,^\circ\text{C}$ :** FPS soutenu et Température ($^\circ\text{C}$) en fonction du temps ($0 \to 600\text{ s}$).
   - **Abaque 5 — Impact de la parallélisation (`sequential` vs `pipelined`) :** speedup FPS vs latence par frame.
   - **Abaque 6 — Charge scène (`0 balle` vs `100 balles`) :** impact sur `post_ms`, `pipeline_ms`, `P_avg` et `E_inf`.
   - **Abaque 7 — Front de Pareto (Latence $p_{95}$ × Énergie $E_{\text{inf}}$ × Précision $\text{mAP}_{50}$)** : lecture inverse depuis les exigences CPS pour identifier les configurations optimales non dominées.

---

## 8. REPORT — Livrables et Structure pour le 20 janvier 2027

### 8.1 Structure recommandée du rapport (≤ 15 pages)
1. **Contexte CPS & Exigences** (1–2 p.) : cinématique robot/balle, dérivation des seuils $< 200\text{ ms}$ et budget batterie.
2. **Protocole de benchmark** (2 p.) : résumé des 8 étapes, séparation calib/test, schéma d'horodatage et banc wattmètre.
3. **Couverture opérateurs & pipeline séquentiel vs parallélisé** (2 p.) : fallbacks CPU, décomposition par étage (`cap`, `pre`, `inf`, `post`), gain du pipelining.
4. **Résultats comparatifs multi-plateformes** (4–5 p.) : Pi 4 vs Pi 5 vs Pi 5+Hailo vs Jetson Orin, FP32/FP16/INT8, 320/640, 0 vs 100 balles, comportement thermique à $40\,^\circ\text{C}$.
5. **Abaques de décision & Front de Pareto** (2 p.) : lecture inverse des abaques et recommandation finale argumentée pour le robot.
6. **Limites, menaces à la validité & Conclusion** (1–2 p.).

### 8.2 Trame de soutenance (15 min + 5 min Q&A)
- **0–3 min :** Problématique CPS (interception balle 0,5 m/s en 4 s $\to$ contraintes latence/énergie).
- **3–6 min :** Rigueur méthodologique (prétraitement identique, replay vs live, calibration disjointe, `P_idle` + intégration énergie).
- **6–11 min :** Résultats clés (décomposition par étage, pipelining, 0 vs 100 balles, throttling, écart FP32/INT8).
- **11–14 min :** Front de Pareto & sélection finale du couple matériel/modèle pour le robot.
- **14–15 min :** Perspectives (microTVM / capteurs RGB-D) + préparation Q&A.
