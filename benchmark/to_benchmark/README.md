# `to_benchmark` — programme benchmarké

Chaîne complète exécutée sur la cible dans son propre venv
(`benchmark/to_benchmark/.venv`) :

1. mise à disposition de l'image (`t1`) ;
2. prétraitement (`t1 → t2`) : niveaux de gris ou couleur RGB/BGR, letterbox,
   filtre passe-haut optionnel, normalisation, mise en forme du tenseur ;
3. inférence + décodage (`t2 → t3`) : détection de la balle et remise en
   coordonnées de l'image d'origine ;
4. post-processing (`t3 → t4`) : estimation de la distance horizontale depuis le
   robot (`horizontal_distance_m`), puis règle de confirmation et envoi de
   l'alerte. La sous-mesure indicative `distance_ms` est incluse dans `post_ms`.

Le programme ne contient aucune politique de campagne (pas de warmup, pas de
télémétrie, pas d'écriture CSV). Le modèle, le backend, le prétraitement, la
distance et l'alerte sont décrits par `ProgramConfig` : aucun modèle n'est codé
en dur. Le schéma du programme est inchangé ; il est construit par le runner à
partir du `program` de `job.json`, lui-même fusionné depuis la campagne TOML.

Le processus benchmarké est lancé par le runner via `to_benchmark.worker`, dans
le venv `benchmark/to_benchmark/.venv`. Les mesures `t1 → t4` restent internes à
ce processus ; seuls le préflight et la remontée des résultats traversent la
frontière inter-processus.

## Profil par défaut et poids actuels

Les poids disponibles (`benchmark/runner/models/ball_yolo26n/`) détectent sur
images **RGB brutes**. Les campagnes initiales utilisent donc :

```toml
[program.defaults.preprocess]
grayscale = false
filter = "none"
kernel_size = 3
replicate_3ch = false
normalize = "div255"
layout = "nchw_float"
color_order = "rgb"
```

Une variante filtrée (niveaux de gris + Laplacien) n'est valide qu'avec un
modèle entraîné sur ces images filtrées ; le paramétrage correspondant reste
disponible dans `PreprocessConfig`.

Backends sélectionnables : `onnx` (ONNX Runtime, providers configurables),
`ultralytics`, `tensorrt` (moteurs `.engine` via `AutoBackend`).
Décodage : `yolo_raw` ou `yolo_e2e`.

Le profil caméra par défaut de `distance` reprend celui de l'URDF (640×480,
FOV 66°, pitch 28°, pose caméra) et est supposé valable pour
`dataset/images/val/`. Seule `horizontal_distance_m` est exposée dans les
résultats.

## Utilisation directe

Le mode normal passe par l'orchestrateur et le runner. Pour un test autonome du
programme, fournir un fichier JSON conforme à `ProgramConfig` :

```sh
./benchmark/to_benchmark/.venv/bin/python -m to_benchmark.app \
    --config /chemin/program.json \
    --source dataset/images/val \
    --duration 10
```
