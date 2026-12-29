# Dataset

## Source

- Jeu de données : « Object Detection - Tennis Ball », Karan Jagtiani, Mendeley Data, version 2 (publiée le 22 décembre 2021)
- Page : https://data.mendeley.com/datasets/ppr8rdw98w/2
- DOI : https://doi.org/10.17632/ppr8rdw98w.2
- Licence : CC BY 4.0

Le jeu brut contient 150 images annotées (une boîte par image). Le dossier `dataset/`
contient la version convertie au format YOLO, prête pour Ultralytics.

## Contenu et vérification

- 150 images JPEG et 150 annotations YOLO, une seule classe : `0: ball`
- Découpage 80 / 20 : 120 images d'entraînement, 30 de validation
- Chaque image possède exactement une boîte englobante, entièrement dans l'image
- Arborescence :
  - `images/train/`, `images/val/` : images d'entrée
  - `labels/train/`, `labels/val/` : annotations YOLO `classe cx cy w h` normalisées dans `[0, 1]`
  - `ball.yaml` : configuration Ultralytics (`path: dataset`, `train: images/train`, `val: images/val`, `names: {0: ball}`)
  - `dataset_summary.json` : résumé de la conversion (sources, effectifs, compteurs, paramètres)

## Production du dataset

La conversion a été réalisée hors dépôt à partir de l'archive Mendeley décompressée dans
`data_raw/mendeley/` (archive non versionnée). Procédure exacte appliquée :

1. **Appariement** : parcours récursif des sources ; chaque image (`.jpg`, `.jpeg`, `.png`,
   `.bmp`, `.webp`) est associée à l'annotation de même nom (`.xml` Pascal VOC prioritaire,
   sinon `.txt` YOLO). Les images sans annotation sont ignorées.
2. **Classes** : toutes les classes annotées sont ramenées à l'unique classe `0: ball`.
3. **Orientation et validation** : image relue avec OpenCV en appliquant l'orientation EXIF.
   Si une annotation VOC indique des dimensions inversées par rapport à l'image décodée
   (`largeur, hauteur` permutées), l'image est écartée car ses boîtes seraient fausses
   (aucune image écartée pour ce cas ici). Si les dimensions VOC diffèrent mais restent
   proportionnelles, les boîtes sont mises à l'échelle.
4. **Boîtes** : coordonnées VOC `(xmin, ymin, xmax, ymax)` en pixels converties en YOLO
   normalisé `(cx, cy, w, h)` ; boîtes bornées à l'image, boîtes de largeur ou hauteur
   inférieure à 1 px ignorées, valeurs écrites avec 6 décimales.
5. **Images** : si le plus grand côté dépasse 1280 px, redimensionnement proportionnel
   (interpolation `INTER_AREA`) ; réencodage JPEG qualité 95. Nommage final :
   `s0_<nom_original>.jpg` et `s0_<nom_original>.txt`.
6. **Découpage** : liste des images triée, mélange aléatoire avec le générateur
   `random.Random(0).shuffle`, puis les 30 premières vont dans `val` (20 %, arrondi) et
   les 120 restantes dans `train`. Ce découpage est déterministe et reproductible.
