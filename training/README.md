# Fine-tuning de YOLO26n

Nous utilisons un modèle YOLO26n fine-tuné pour détecter des balles de tennis fixes et en mouvement.

Le dataset est dans `dataset/` et les sorties d'entraînement dans `training/out/`.


## Lancer l'entraînement

```sh
./training/run.sh

# Test rapide :
./training/run.sh --epochs 3 --imgsz 320
```

> [!NOTE]
> Sans GPU NVIDIA, l'entraînement tourne sur CPU.
> Il est dont lent : compter de l'ordre d'une à quelques minutes par epoch pour ~150 images à 640.

L'entraînement tourne dans Docker (`training/Dockerfile`) :
- `dataset/` est monté en lecture seule dans le conteneur, `training/out/` en écriture ;
- les dépendances sont installées dans l'image au build, dans une couche mise en cache par Docker et reconstruite seulement si `training/pyproject.toml` change ;
- le GPU est utilisé automatiquement si le runtime NVIDIA est disponible.

Les poids de départ `yolo26n.pt` sont téléchargés automatiquement dans `training/out/` s'ils sont absents (release officielle Ultralytics).
La sortie de l'entrainement est dans `out/` :
- `yolo26n.pt` : poids de départ COCO (téléchargés automatiquement si absents)
- `ball_yolo26n.pt` : meilleurs poids après affinage
- `ball_yolo26n.json` : métriques de validation et configuration
- `runs/train/ball_yolo26n/` : courbes, résultats et prédictions de validation
