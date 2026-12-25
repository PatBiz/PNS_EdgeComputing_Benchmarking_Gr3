# PNS_EdgeComputing_Benchmarking_Gr3

## 2 – Workload (modèle + données)

Modèle : YOLO 26n, entraîné ou affiné sur la balle.
Dataset : set de photos prise entre 0,5 et 2 m, sous plusieurs éclairages et sur plusieurs fonds.
Garde un jeu de calibration séparé du jeu de test pour la quantification, sinon l'accuracy est surestimée.
Fixe et documente le prétraitement : méthode de redimensionnement, normalisation, ordre des canaux de couleur.
Utilise un flux enregistré puis rejoué identique sur chaque matériel. La caméra en direct sert uniquement à mesurer l'étape capteur.

## 3 – Variables

Fixées : architecture du modèle, dataset, prétraitement, nombre de runs, boîtier.
Variées : plateforme (parmi Pi 4/5, Jetson Orin), précision (FP32/FP16/INT8), résolution d'entrée (par ex. 320 / 640), mode d'alimentation, distance de la balle et température ambiante (17 / 40 °C).

## 4 – Metrics : prends les définitions du cours (slide 25) et précise toujours les deux timestamps de chaque latence. Pour toi :

latence de bout en bout et latence du pipeline (p50/p95/p99), avec le temps de chaque étage ;
FPS soutenu et images perdues ;
puissance au repos et en charge, mJ par image ;
recall/mAP mesurés sur le matériel, avec la perte par rapport à FP32 ;
température et fréquence CPU/accélérateur, RAM maximale.

 ## 5 – Setup

Wattmètre USB-C ou DC -Jack comme référence,.
Même alimentation, mêmes câbles, même port USB 3. Gouverneur et mode d'alimentation fixés. Services inutiles arrêtés.


## 6 – Measure

60 s au repos d'abord, puis préchauffage, puis au moins 10 min par configuration. Garde tous les échantillons.
Utilise un timer monotone (time.perf_counter) et horodate chaque étage. Aligne les timestamps avec la trace de puissance.
Pour la latence de bout en bout (de l'événement physique à la décision), fais apparaître un repère visible par la caméra à un instant connu : une LED qui s'allume, ou une balle affichée sur un écran avec son timestamp.
Mélange l'ordre des runs entre plateformes pour éviter les biais de dérive.

## 7 – Analyze

5 répétitions par configuration, résumées en médiane + IQR. Trace la CDF de la latence et des boîtes à moustaches.
Rejette toute configuration sous ton seuil de qualité.
Construis les abaques :
recall en fonction de la distance (0,5 - 2 m), une courbe par plateforme et par résolution ;
latence p95 en fonction de la résolution d'entrée, avec une ligne à 200 ms ;
FPS et température en fonction du temps à 40 °C (throttling).
Lis ensuite les abaques à l'envers : pars de tes exigences et liste les configurations faisables.

## Affinage du modèle (YOLO26n → balle de tennis)

1. Télécharger le dataset Mendeley « Object Detection - Tennis Ball » (CC BY 4.0, DOI 10.17632/ppr8rdw98w.2) avec le bouton « Download All », puis le décompresser dans `data_raw/mendeley/`.
2. Convertir en dataset YOLO 1 classe (train/val) :
   `python prepare_dataset.py --src data_raw/mendeley --out datasets/ball`
3. Affiner :
   `python train_ball.py --data datasets/ball/ball.yaml`
   (test rapide : `--epochs 3 --imgsz 320`)
4. Résultat : `models/ball_yolo26n.pt` + métriques dans `models/ball_yolo26n.json`, courbes dans `runs/train/ball_yolo26n/`.
5. Tester : `python detect_ball.py --backend ultralytics --model models/ball_yolo26n.pt --source 0 --imgsz 320 --show`

Les jeux de calibration INT8 et de test viennent de nos propres images (caméra de la plateforme), jamais du dataset public.

## Dépendances pour TensorRT (Jetson)

### Pour générer les fichiers `.engine` depuis ONNX

1. TensorRT est installé via JetPack (commande: `apt install tensorrt`)
2. Générer les engines avec le script fourni:
   ```bash
   cd ~/Documents/PNS_EdgeComputing_Benchmarking_Gr3
   bash generate_tensorrt_engines.sh
   ```
   Les fichiers `.engine` seront générés dans `models/`

### Pour exécuter les benchmarks TensorRT

Deux dépendances Python manquantes sur Jetson JetPack doivent être installées :

#### 1. Bindings Python de TensorRT

```bash
sudo apt install python3-libnvinfer
```

#### 2. PyTorch (gestion mémoire GPU et contextes CUDA)

PyTorch fournit l'accélération GPU pour TensorRT. Il gère correctement les contextes CUDA et évite les erreurs de cleanup.

**Pour JetPack 5.1.1 avec Python 3.8 (Jetson Orin Nano):**

```bash
# Télécharger la version NVIDIA pré-compilée
cd ~/Downloads
wget https://developer.download.nvidia.cn/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl

# Installer PyTorch avec GPU support
pip install ./torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl

# Installer TorchVision compatible (sans dependencies additionnelles)
pip install torchvision==0.16.0 --no-deps
```

#### 3. Vérifier l'installation

```bash
python3 -c "import torch; print('GPU available:', torch.cuda.is_available())"
```

Doit afficher: `GPU available: True`

#### 4. Lancer les benchmarks TensorRT

```bash
./run_jetson_benchmark.sh
# Choix [1-4]: 3 (TensorRT)
```

**Note**: PyTorch avec support GPU est fourni par NVIDIA pré-compilé pour chaque version de JetPack. Ne pas utiliser `pip install torch` standard, qui n'inclut pas le support GPU pour aarch64.
