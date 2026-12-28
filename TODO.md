# TODO — Support réel des modèles INT8 (TensorRT)

Aujourd'hui, les variantes INT8 de la campagne `jetson_orin` sont déclarées,
mais un moteur `.engine` INT8 absent produit un run `not_feasible` : le runner
ne génère pas de moteur INT8 et n'en fabrique pas silencieusement.

Pour supporter réellement un modèle INT8 sur Jetson Orin Nano, il faut :

## 1. Jeu de calibration dédié

- [ ] Constituer un jeu de calibration **distinct du jeu de test/validation**
  et du jeu d'entraînement, représentatif des conditions réelles (mêmes
  distances 0,5–2 m, éclairages, arrière-plans et caméra).
- [ ] Documenter sa provenance, sa licence et son nombre d'images.
- [ ] Éviter toute fuite : les images de calibration ne doivent jamais servir à
  l'évaluation de la précision.

## 2. Chaîne de génération INT8

- [ ] Choisir la méthode de quantification : `trtexec --int8` avec cache de
  calibration, ou export Ultralytics `int8=True` avec `data=...` (dataset YAML
  de calibration).
- [ ] Générer les moteurs aux noms attendus par la campagne :
  `ball_yolo26n_320_int8.engine` et `ball_yolo26n_640_int8.engine` dans
  `benchmark/runner/models/ball_yolo26n/`.
- [ ] Stocker et versionner le cache/dataset de calibration nécessaire à une
  régénération reproductible (ou documenter précisément sa génération).
- [ ] Étendre `benchmark_runner/jetson_orin/tensorrt.py` pour générer les
  moteurs INT8 au préflight uniquement lorsque le dataset/cache de calibration
  est disponible ; sinon conserver un `not_feasible` explicite.

## 3. Runtime et prétraitement

- [ ] Vérifier les types et le layout d'entrée/sortie du moteur INT8 dans
  `benchmark/to_benchmark` (prétraitement, normalisation, quantification des
  entrées/sorties, `decode`).
- [ ] Valider que le prétraitement des images de calibration INT8 est identique
  à celui du déploiement (RGB brut, letterbox, `/255`, NCHW float32).
- [ ] Mettre à jour si besoin les backends (`to_benchmark/backends.py`) et les
  contrôles de préflight pour les moteurs INT8.

## 4. Validation et critères d'acceptation

- [ ] Évaluer la précision du moteur INT8 (mAP, recall par distance) face aux
  moteurs FP32 et FP16 sur le jeu de test dédié.
- [ ] Fixer et documenter un seuil d'acceptation (ex. perte de mAP/recall
  maximale tolérée) avant d'exposer les résultats INT8.
- [ ] Mesurer latence, débit, température et consommation dans les mêmes
  conditions que FP32/FP16.

## 5. Documentation

- [ ] Documenter les versions JetPack / TensorRT / CUDA / hardware utilisées
  pour produire chaque moteur INT8.
- [ ] Mettre à jour `docs/protocol.md`, `benchmark/runner/README.md` et
  `benchmark/README.md` avec la procédure INT8 complète.
