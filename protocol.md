# PROTOCOLE DE BENCHMARKING

# Objectif

Déployer un modèle de détection de balle sur une caméra alimentée par batterie, et choisir la plateforme edge (et sa configuration) qui respecte les exigences de réactivité et d'autonomie avec la meilleure efficacité énergétique.


# Question(s)

Quelle plateforme edge est la plus adaptée parmi :
- Raspberry Pi 4
- Raspberry Pi 5 + Hailo
- Jetson Orin Nano 4 Go (carte reComputer J401, dissipateur + ventilateur, boîtier alu)

Quelle configuration (format numérique, résolution d'entrée, mode d'alimentation) conserver sur la plateforme retenue ?

## Exigences

| Exigence                         | Valeur                                                                                     | Type                    |
|----------------------------------|--------------------------------------------------------------------------------------------|-------------------------|
| Réactivité (bout en bout, p95)   | ≤ 500 ms (objectif : ≤ 200 ms)                                                             | Éliminatoire / Objectif |
| Autonomie                        | ≥ 20 min en fonctionnement continu sur LiPo 11,1 V 1800 mAh (LB-012), marge visée : 25 min | Éliminatoire            |
| Qualité de détection (0,5 à 2 m) | recall ≥ 80 %                                                                              | Éliminatoire            |
| Stabilité thermique à 40 °C      | throttling thermique < 85%                                                                 | Objectif                |

Budget de puissance : la batterie stocke ≈ 20 Wh (11,1 V × 1,8 Ah). Avec ≈ 80 % utilisable et ≈ 90 % de rendement de conversion, on obtient ≈ 40 W de puissance moyenne maximale pour 20 min, et ≈ 30 W pour 30 min. À confirmer par le test de décharge réel.

## Critères de classement (parmi les configurations qui passent les éliminatoires)

1. Énergie par image (mJ/image) et autonomie estimée
2. Marge sur la latence (p95 et p99 vs 200 ms et 500 ms)
3. FPS soutenu
4. Robustesse de la qualité (perte de mAP/recall vs FP32)
5. Complexité de mise en œuvre (toolchain, conversion, maintenance), noté qualitativement


# Pipeline évalué

| Phase                         | Rôle                                                                  | Début → fin |
|-------------------------------|-----------------------------------------------------------------------|-------------|
| Acquisition                   | Capture de l'image                                                    | t0 → t1     |
| Pré-processing                | Letterbox, conversion BGR → RGB, normalisation                        | t1 → t2     |
| Inférence                     | Détection de la balle (transfert + calcul + transfert retour)         | t2 → t3     |
| Post-processing               | Décodage, seuil, distance de la balle, confirmation, envoi de l'alerte | t3 → t4     |
| Réception (mesure uniquement) | L'alerte arrive chez le récepteur                                     | t4 → t5     |

## Définition des timestamps

- t0 : événement physique (balle affichée sur l'écran de test, horodatée).
- t1 : image disponible en mémoire côté application.
- t2 : image prétraitée prête à être envoyée au modèle.
- t3 : sorties du modèle disponibles et décodées, décision prise (balle oui/non, distance et azimut si la balle est détectée).
- t4 : appel d'envoi de l'alerte retourné côté plateforme.
- t5 : alerte reçue par le récepteur de test (même horloge que t0).

## Latences rapportées (toujours avec leurs deux timestamps)

- **Bout en bout** = t0 → t5 (événement physique → alerte reçue).
- **Pipeline** = t1 → t4 (image en mémoire → alerte émise).
- **Par phase** : pré-processing (t1→t2), inférence (t2→t3, détaillée si possible en transfert entrée / calcul / transfert sortie), post-processing (t3→t4).
- Pour chacune : p50 / p95 / p99.

## Choix d'implémentation à figer et documenter

- **Pré-processing** (`--preproc rgb`, défaut de `detect_ball_bench.py`) : letterbox au format d'entrée (ratio conservé, `INTER_LINEAR`, padding gris 114) → conversion BGR → RGB → normalisation `/255` en float32 NCHW (uint8 NHWC pour Hailo, normalisation intégrée au HEF). Paramètres enregistrés dans chaque `.meta.json`. Même version d'OpenCV, même nombre de threads sur toutes les plateformes. Une variante accélérée (GPU/VPI sur Jetson) peut être testée à part, mais la référence reste l'implémentation CPU identique.
- **Inférence** : YOLO26n affiné sur la balle de tennis (`models/ball_yolo26n.pt`), **sur des images RGB**. Le pré-processing fait partie du contrat du modèle : il doit être identique à l'entraînement, à la calibration INT8 et au déploiement.
  - *Variante « edge » abandonnée* (niveaux de gris → passe-haut Laplacien) : elle reste disponible (`--preproc edge`) mais exigerait un modèle entraîné sur images filtrées. Avec le modèle RGB, elle ne détecte la balle que sur ≈ 10 % des images d'un test synthétique, contre 100 % en RGB.
- **Post-processing** : seuil de confiance, NMS si l'export n'est pas end-to-end, estimation de la distance de la balle, et règle de confirmation (ex. N images consécutives). Cette règle ajoute de la latence, donc elle est fixée et rapportée. Canal d'alerte fixé (ex. UDP ou MQTT, taille de message, lien Ethernet), identique sur chaque plateforme.
- **Distance de la balle** (`postprocessing.py`) : modèle sténopé, distance = f × D / d, avec D = 6,7 cm (balle de tennis), d le diamètre apparent de la boîte (moyenne largeur/hauteur, dimension coupée ignorée au bord de l'image) et f la focale en pixels, **calibrée** à 0,5 / 1 / 2 m (`postprocessing.py calibrate` → `camera.json`). Sans calibration, valeurs constructeur de la Pi Camera v2 (IMX219 : focale 3,04 mm, pixels 1,12 µm → f ≈ 2714 px à 3280 px de large, mise à l'échelle selon la résolution ; HFOV ≈ 62,2°), valables seulement pour un mode capteur non recadré. Sorties : profondeur, distance euclidienne, azimut. Calcul fait avant t3, donc inclus dans la latence de post-processing. L'erreur de calibration par distance est reportée.
- **Architecture logicielle** : boucle séquentielle, une image en vol, politique « dernière image » (les anciennes sont écartées). Mode pipeline parallèle éventuellement testé à part pour le débit.


# Protocole

## Goal

Produire des abaques qui disent, pour chaque plateforme et chaque configuration, si les exigences sont tenues et avec quelle marge.

| Abaque                                                                       | Ce qu'il permet d'observer                                        |
|------------------------------------------------------------------------------|-------------------------------------------------------------------|
| Recall vs distance (0,5 à 2 m), une courbe par plateforme × résolution       | Où la détection décroche, et ce que coûte la baisse de résolution |
| Recall/mAP par format numérique (FP32/FP16/INT8), par plateforme             | Coût réel de la quantification sur chaque matériel                |
| Latence p95 vs résolution, lignes à 200 ms et 500 ms                         | Configurations faisables par plateforme                           |
| Latence par phase (barres empilées pré / inférence / post) par configuration | Phase dominante, donc où optimiser                                |
| CDF de la latence bout en bout                                               | Queue de distribution (p95/p99), risque de dépassement            |
| FPS et température vs temps à 40 °C                                          | Throttling et régime soutenu                                      |
| Puissance vs FPS, et mJ/image vs résolution                                  | Efficacité énergétique et point de fonctionnement optimal         |
| Autonomie mesurée (min) vs configuration, avec ligne à 20 min                | Validation de la contrainte batterie                              |
| Front de Pareto recall × mJ/image (et recall × latence p95)                  | Choix final : configurations non dominées                         |


## Workload (modèle + données)

**Modèle** : YOLO26n affiné sur la balle, sur images RGB (dataset public Mendeley « Object Detection - Tennis Ball », CC BY 4.0, complété par nos images).

**Dataset**
- Photos prises entre 0,5 et 2 m, sous plusieurs éclairages et sur plusieurs fonds.
- Trois jeux séparés : entraînement, calibration (quantification INT8) et test. La calibration ne doit jamais recouper le test, sinon l'accuracy est surestimée.
- Aucune transformation préalable du dataset : le même pré-processing (letterbox RGB) est appliqué à l'entraînement, à la calibration et au test.

**Flux rejoué**
- Séquence enregistrée puis rejouée à l'identique sur chaque matériel, chargée en RAM pour éviter les effets du disque.
- Elle contient des segments **sans balle**, **avec balle** et des **apparitions de balle** à instants connus. Le post-processing (envoi d'alerte) ne se déclenche que sur détection, donc la latence bout en bout n'est mesurée que sur les apparitions et les faux positifs sur les segments sans balle.
- La caméra réelle ne sert qu'à mesurer l'étape d'acquisition (t0→t1), une fois par plateforme, avec la même caméra et le même mode capteur.

**Matrice de configurations** (tous les formats ne sont pas disponibles partout, donc pas de plan factoriel complet)

| Plateforme             | Formats testés                | Pré-processing | Inférence              | Framework d'inférence                        | Post-processing |
|------------------------|-------------------------------|----------------|------------------------|----------------------------------------------|-----------------|
| Raspberry Pi 4         | FP32, INT8 (FP16 si supporté) | CPU            | CPU                    | ONNX Runtime avec `XNNPACKExecutionProvider` | CPU             |
| Raspberry Pi 5 + Hailo | INT8                          | CPU            | NPU Hailo-8L (13 TOPS) | HailoRT (modèle compilé HEF)                 | CPU             |
| Jetson Orin Nano 4 Go  | FP16, INT8 (FP32 en référence)| CPU            | GPU                    | TensorRT                                     | CPU             |

Point à vérifier tôt : la compatibilité de YOLO26n avec chaque chaîne de conversion (notamment la compilation Hailo). Si un export échoue, noter la configuration comme « non faisable » plutôt que la retirer en silence.


## Variables

**Fixées** : architecture du modèle, dataset et flux rejoué, pré-processing (letterbox RGB) et calibration caméra (`camera.json`), post-processing et canal d'alerte, caméra et mode capteur (FPS fixé), nombre de répétitions, boîtier, alimentation de référence, version des logiciels.

**Variées** : plateforme, format numérique (selon la matrice), résolution d'entrée (320 / 640), mode d'alimentation (Jetson : modes `nvpmodel` disponibles pour la variante 4 Go ; Pi : gouverneur fixé), température ambiante (17 / 40 °C), distance de la balle (portée par le dataset).


## Metrics

**Latence** (p50/p95/p99, avec les deux timestamps) : bout en bout, pipeline, et par phase.

**Débit** : FPS soutenu sur la fenêtre stabilisée (après préchauffage), images perdues (images fournies − images traitées).

**Qualité** (mesurée sur le matériel, pas sur le PC d'entraînement) : recall, précision, mAP, perte vs FP32, faux positifs par heure sur les segments sans balle, nombre d'alertes manquées ou en double.

**Énergie** : puissance au repos et en charge, mJ/image = (puissance moyenne en charge × durée) ÷ images traitées. Reporter la valeur brute et la valeur nette (repos soustrait).

**Système** : température, fréquence CPU/GPU/accélérateur, RAM maximale, événements de throttling.

**Autonomie** : durée réelle jusqu'à la tension de coupure (phase 4 uniquement).


## Setup

**Alimentation et mesure**
- Phases 1 à 3 : alimentation stabilisée de référence, avec wattmètre en série (USB-C ou DC), même alimentation, mêmes câbles et même port pour tous. Échantillonnage de puissance ≥ 10 Hz, enregistré.
- Phase 4 : alimentation réelle par la LiPo 3S (9,0 à 12,6 V), wattmètre entre la batterie et la plateforme. Les Raspberry Pi demandent un convertisseur 5 V dont le rendement est inclus dans la mesure. Vérifier dans la datasheet la plage d'entrée de la carte J401. Prévoir une coupure basse tension (≈ 3,3 V/cellule) pour protéger la batterie et éviter les brownouts, et décharger sous surveillance (sac anti-feu).
- La puissance doit inclure caméra, ventilateur du Jetson et radio éventuelle.

**Plateforme**
- Gouverneur CPU et mode d'alimentation fixés, services inutiles arrêtés, même version d'OS et de bibliothèques, ventilation/dissipation notée pour chaque plateforme.

**Récepteur de test (PC)**
- Un seul PC affiche le stimulus (balle + timestamp) **et** reçoit l'alerte. t0 et t5 sont donc sur la même horloge, sans synchronisation réseau. Le délai d'affichage (écran) et l'exposition de la caméra sont un biais constant à mesurer une fois et à reporter. Un petit sous-ensemble de mesures peut être recoupé avec une LED + analyseur logique sur une sortie GPIO déclenchée à t4.
- Les horodatages côté plateforme (t1 à t4) utilisent `time.perf_counter` (ou équivalent monotone) et sont alignés avec la trace de puissance par un repère de synchronisation commun (ex. impulsion de charge au début du run).

**Température**
- 17 °C : ambiante de la salle, relevée. 40 °C : enceinte thermique ou boîte chauffée, stabilisée avant le run, avec capteur de température proche de la carte.

**WarmUp**
tabilisé quand, sur une fenêtre glissante de 60 s :

- Pente de température < 0,5 °C/min
- FPS moyen de la fenêtre à ± 2 % de la fenêtre précédente


## Measure

Pour chaque run :
1. 60 s au repos (puissance de base).
2. **Préchauffage** (voir définition ci-dessous), jusqu'à stabilisation.
3. **Repère de synchronisation** (impulsion de charge) marquant la fin du warmup et le début de la fenêtre de mesure.
4. Au moins 2 min de mesure, en rejouant la séquence en boucle. Garder tous les échantillons bruts.

### Préchauffage (warmup)

Le warmup rejoue **la même séquence que la mesure** (jamais au repos, jamais une autre entrée), en boucle, avec la politique « dernière image ». Il recouvre deux transitoires distincts, traités dans une seule boucle d'exécution :

- **Warmup logiciel** (pour la latence) : les premières inférences sont lentes pour des raisons hors régime réel (allocation mémoire, chargement des poids, première compilation de noyaux, init du pipeline — notamment HailoRT, montée en fréquence du gouverneur). On **jette les N premières inférences** de toute analyse de latence. N ≈ 50 à 200 images (ou ~30 s), fixé par plateforme et documenté. Critère : la latence par image ne décroît plus.
- **Warmup thermique** (pour le FPS soutenu et le throttling) : la puce chauffe et le FPS converge vers son régime soutenu. À 40 °C ce régime peut être *throttlé* — c'est voulu, c'est l'objet de la phase 3.

**Critère de stabilisation (identique sur toutes les plateformes et tous les runs)** — stabilisé quand, sur une fenêtre glissante de 60 s :
- pente de température < 0,5 °C/min, **et**
- FPS moyen de la fenêtre à ± 2 % de la fenêtre précédente, **et**
- aucun nouvel événement de throttling thermique (`vcgencmd get_throttled` bit 3, 0x8) depuis 60 s.

Les données du warmup sont **conservées mais taguées « warmup »** : elles ne comptent pas dans les percentiles de latence ni dans le FPS soutenu, mais servent à l'abaque « FPS et température vs temps » et à prouver que la stabilisation a eu lieu. Le mJ/image n'intègre que la fenêtre de mesure (à partir du repère de synchronisation), pas le transitoire.

Autres règles :
- Ordre des runs mélangé entre plateformes et configurations pour éviter les biais de dérive (température de la salle, état de la batterie).
- Contrôle de cohérence avant chaque série : somme des latences par phase ≈ latence du pipeline, et nombre d'alertes cohérent avec la vérité terrain.

### Montée en charge (pour contenir la combinatoire)

| Phase                  | Contenu                                                                                                                            | Durée par config. |
|------------------------|------------------------------------------------------------------------------------------------------------------------------------|-------------------|
| 0. Validation          | Modèle entraîné (RGB), exports réussis, qualité vérifiée sur PC puis sur cible, pipeline fonctionnel de bout en bout | n/a               |
| 1. Tri rapide          | Toutes les configurations, 17 °C, 1 run de 3 min : on écarte celles qui dépassent 500 ms ou ratent le seuil de qualité             | 3 min             |
| 2. Caractérisation     | Configurations restantes : 5 répétitions de 10 min, à 17 °C, tous formats et résolutions                                           | 5 × 10 min        |
| 3. Contraintes sévères | Configurations retenues : 40 °C, modes d'alimentation                                                                              | 5 × 10 min        |
| 4. Autonomie réelle    | Finalistes (≈ 2 à 3), sur la LiPo réelle, batterie pleine, jusqu'à la tension de coupure, au moins 2 décharges                     | jusqu'à coupure   |


## Analyze

- 5 répétitions par configuration, résumées en médiane + IQR. CDF de la latence, boîtes à moustaches par phase.
- Rejeter toute configuration qui ne passe pas les exigences éliminatoires (voir « Exigences ») : latence p95 ≤ 500 ms, qualité sous le seuil, throttling à 40 °C, autonomie < 20 min.
- Construire les abaques listés dans « Goal ».
- Lecture inversée : partir des exigences et lister les configurations faisables, avec leur marge sur 200 ms, sur 500 ms et sur 20 min d'autonomie.
- Classer les configurations faisables par énergie/image puis marge de latence, et présenter le front de Pareto. Les critères qualitatifs (complexité de mise en œuvre) départagent à égalité.
- Valider les écarts entre plateformes par la dispersion inter-répétitions : une différence plus petite que l'IQR n'est pas conclusive.


## Report

- Tableau de synthèse : une ligne par configuration, avec statut (faisable / éliminée + raison), latence p95 bout en bout, latence par phase, FPS, recall, mJ/image, autonomie, température max.
- Les abaques.
- Recommandation : plateforme + configuration retenues, avec marges et risques.
- Limites : biais écran/caméra, représentativité du dataset, une seule batterie testée, conditions thermiques simulées.
- Annexes : versions logicielles, paramètres du pré-processing (`.meta.json`), calibration caméra (`camera.json`), commandes de conversion, données brutes.
