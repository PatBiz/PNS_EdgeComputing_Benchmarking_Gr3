# PNS_EdgeComputing_Benchmarking_Gr3

## Affinage du modèle (YOLO26n → balle de tennis)

1. Le dataset YOLO est déjà prêt dans `dataset/` (voir `dataset/README.md` pour la source et sa production).
2. Affiner :
   `python training/src/main.py --data dataset/ball.yaml`
   (test rapide : `--epochs 3 --imgsz 320`)
3. Résultat : tout est dans `training/out/` : `ball_yolo26n.pt`, métriques dans `ball_yolo26n.json`, courbes dans `runs/train/ball_yolo26n/`.
4. Tester : `python detect_ball.py --backend ultralytics --model training/out/ball_yolo26n.pt --source 0 --imgsz 320 --show`

Les jeux de calibration INT8 et de test viennent de nos propres images (caméra de la plateforme), jamais du dataset public.
