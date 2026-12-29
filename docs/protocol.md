# PROTOCOLE DE BENCHMARKING

# Objectif

Déployer un modèle de détection de balle sur une caméra alimentée par batterie, et choisir la plateforme edge (et sa configuration) qui respecte les exigences de réactivité et d'autonomie avec la meilleure efficacité énergétique.


# Question(s)

Quelle plateforme edge est la plus adaptée parmi :
- Raspberry Pi 4
- Raspberry Pi 5
- Jetson Orin Nano 4 Go (carte reComputer J401, dissipateur + ventilateur, boîtier alu)

Quelle configuration (format numérique, résolution d'entrée, mode d'alimentation) conserver sur la plateforme retenue ?

## Exigences

| Exigence                         | Valeur                                                                                     | Type                    |
|----------------------------------|--------------------------------------------------------------------------------------------|-------------------------|
| Réactivité (bout en bout, p95)   | ≤ 500 ms (objectif : ≤ 200 ms)                                                             | Éliminatoire / Objectif |
| Autonomie                        | ≥ 20 min en fonctionnement continu sur LiPo 11,1 V 1800 mAh (LB-012), marge visée : 25 min | Éliminatoire            |
| Qualité de détection (0,5 à 2 m) | recall ≥ 80 %                                                                              | Éliminatoire            |
| Stabilité thermique à 40 °C      | throttling thermique < 85%                                                                 | Objectif                |

**Budget de puissance :** <!-- TODO: À corriger pour tenir compte des autres taches du robot (e.g contrôle du moteur, etc.) -->
La batterie stocke ≈ 20 Wh (11,1 V × 1,8 Ah).
Avec ≈ 80 % utilisable et ≈ 90 % de rendement de conversion, on obtient ≈ 40 W de puissance moyenne maximale pour 20 min, et ≈ 30 W pour 30 min.
<!-- TODO: À confirmer par le test de décharge réel. -->

## Critères de classement

1. Énergie par image (mJ/image) et autonomie estimée
2. Marge sur la latence (p95 et p99 vs 200 ms et 500 ms)
3. FPS soutenu
4. Robustesse de la qualité (perte de mAP/recall vs FP32)
5. Complexité de mise en œuvre (toolchain, conversion, maintenance), noté qualitativement


# Pipeline évalué

La campagne de référence rejoue le jeu de validation `dataset/images/val/` (30 images), préchargé en RAM sur la cible.
L'acquisition caméra (`t0 → t1`) et la réception de l'alerte (`t4 → t5`) ne sont pas mesurées dans la campagne.
Donc seul la pipeline de `t1` à `t4` est mesurée (voir tableau ci-dessous).

| Phase                         | Rôle                                                                   | Début → fin |
|-------------------------------|------------------------------------------------------------------------|-------------|
| Acquisition _(hors campagne)_ | Capture de l'image                                                     | t0 → t1     |
| Pré-processing                | Mise en forme du tenseur (RGB brut par défaut ; filtre passe-haut optionnel si le modèle le requiert) | t1 → t2 |
| Inférence + décodage          | Détection de la balle et décodage/NMS des sorties                      | t2 → t3     |
| Post-processing               | Estimation de la distance horizontale, seuil, règle de confirmation, décision et envoi de l'alerte | t3 → t4 |
| Réception _(hors campagne)_   | L'alerte arrive chez le récepteur                                      | t4 → t5     |

## Définition des timestamps

- t0 : événement physique _(hors campagne)_.
- t1 : image disponible en mémoire côté application.
- t2 : image prétraitée prête à être envoyée au modèle.
- t3 : sorties du modèle disponibles, décodées et remises dans le repère image.
- t4 : post-processing terminé (distance horizontale estimée, décision de confirmation et appel d'envoi de l'alerte retournés côté plateforme).
- t5 : alerte reçue par le récepteur de test _(hors campagne)_.

La métrique officielle de distance dans les résultats est `horizontal_distance_m` (distance horizontale balle–robot).
Le profil caméra par défaut est celui de l'URDF (640×480, FOV 66°, pitch 28°, pose caméra) ;
il est supposé valable pour `dataset/images/val/` et reste configurable.
La cohérence physique exacte des distances n'est pas un critère du benchmark.

## Latences rapportées (toujours avec leurs deux timestamps)

- **Pipeline** = t1 → t4 (image en mémoire → post-processing terminé) : métrique principale.
- **Par phase** : pré-processing (t1→t2), inférence + décodage (t2→t3), post-processing (t3→t4, incluant l'estimation de la distance horizontale, la confirmation et l'alerte).
  La somme des phases est contrôlée égale à la latence pipeline.
  L'estimation de la distance fait partie du post-processing ;
  sa sous-mesure `distance_ms` est rapportée à titre indicatif dans `frames.csv` (elle est incluse dans `post_ms`).
- Pour chacune : p50 / p95 / p99.
- `t0 → t5` (bout en bout) n'est pas mesuré dans la campagne de référence.

## Choix d'implémentation à figer et documenter

- **Pré-processing** : le prétraitement fait partie du contrat du modèle. Les poids actuellement disponibles détectent sur images **RGB brutes** : la campagne de référence utilise donc `grayscale: false`, `filter: "none"`, `color_order: "rgb"` (redimensionnement/letterbox et normalisation). Une variante filtrée (niveaux de gris → filtre passe-haut type Laplacien → normalisation → réplication sur 3 canaux si le modèle l'exige) n'est valide qu'avec des poids entraînés sur ces images filtrées.
    Même version d'OpenCV, même nombre de threads sur toutes les plateformes. Une variante accélérée (GPU/VPI sur Jetson) peut être testée à part, mais la référence reste l'implémentation CPU identique.
- **Inférence** : YOLO26n entraîné ou affiné sur le jeu de données, avec un prétraitement identique entre entraînement et déploiement.
    Le prétraitement fait partie du contrat du modèle : les poids actuels sont entraînés sur des images RGB brutes ; un modèle entraîné sur images filtrées ne doit être évalué qu'avec le même filtre. Aucun mélange de contrats entre poids et prétraitement n'est autorisé.
- **Post-processing** : estimation de la distance horizontale (géométrie de la boîte englobante, diamètre apparent d'une balle de 6,7 cm, profil caméra et pose URDF ;
    seule `horizontal_distance_m` est exposée dans les résultats officiels), seuil de confiance, NMS si l'export n'est pas end-to-end, et règle de confirmation (ex. N images consécutives).
    Cette règle ajoute de la latence, donc elle est fixée et rapportée.
    Canal d'alerte fixé (ex. UDP ou MQTT, taille de message, lien Ethernet), identique sur chaque plateforme.
- **Architecture logicielle** : boucle séquentielle, une image en vol, politique "dernière image" (les anciennes sont écartées).
    Un mode pipeline parallèle est disponible en option (`execution_mode: "pipelined"` ou `--pipelined`) pour mesurer le débit à part.
- **Implémentation** : tout le dispositif est sous `benchmark/`. Le programme benchmarké est dans `benchmark/to_benchmark/`, le paquet runner unique dans `benchmark/runner/` (socle `benchmark_runner.common` et sous-modules `raspberry_pi_4`, `raspberry_pi_5`, `jetson_orin`), l'orchestrateur hôte dans `benchmark/orchestrator/` et les campagnes TOML dans `benchmark/campaigns/<plateforme>/config.toml`. Le point d'entrée unique est `benchmark/run.sh --campaign ...`.
    Les Raspberry Pi sont CPU uniquement (pas de NPU/Hailo) ; la Jetson utilise le GPU/TensorRT. Le runner et le processus benchmarké tournent dans des venvs séparés (`benchmark/runner/.venv` et `benchmark/to_benchmark/.venv`), préparés par `benchmark/run.sh` avec les seuls extras requis par la campagne.


## Format des campagnes et environnements

Chaque campagne est un fichier TOML unique
`benchmark/campaigns/<plateforme>/config.toml` : il décrit la cible (`[target]`),
les options d'exécution (`[run]`), les réglages plateforme (`[platform]`) et les
variantes de modèle (`[[variants]]`) avec leurs surcharges de prétraitement,
post-processing, distance et alerte. Les chemins de modèles sont relatifs à
`benchmark/runner/` (`models/ball_yolo26n/...`). Les exports déclarés mais
absents (INT8/FP16, moteurs TensorRT `.engine`) restent dans le plan et
produisent un run `not_feasible` motivé au préflight.

`benchmark/run.sh --campaign <config.toml>` valide la campagne avant toute
création de venv ou connexion SSH, puis crée ou répare uniquement les
environnements nécessaires (`benchmark/orchestrator/.venv`,
`benchmark/runner/.venv`, `benchmark/to_benchmark/.venv`) avec les extras
déduits des backends et du canal d'alerte. Les résultats sont rapatriés
exclusivement côté hôte sous `benchmark/result/<cible>/<campagne>/`.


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

**Modèle** : YOLO26n entraîné ou affiné sur la balle. Les poids actuels sont entraînés sur images RGB brutes ; une variante filtrée n'est évaluée qu'avec des poids entraînés sur le même prétraitement (voir plus haut).

**Dataset**
- Photos prises entre 0,5 et 2 m, sous plusieurs éclairages et sur plusieurs fonds.
- Trois jeux séparés : entraînement, calibration (quantification INT8) et test. La calibration ne doit jamais recouper le test, sinon l'accuracy est surestimée.
- Le dataset est conservé en RGB brut pour le contrat actuel. Toute variante filtrée doit transformer entraînement, calibration et test avec exactement le même filtre.

**Flux rejoué**
- Le benchmark rejoue hors-ligne le jeu de validation `dataset/images/val/` (30 images annotées), chargé en RAM sur chaque cible pour éviter les effets du disque.
- Les timestamps sont pris sur la cible avec `time.perf_counter_ns` (`t1` → `t4`) ; l'orchestrateur ne mesure rien lui-même.
- Les annotations servent de vérité terrain pour l'évaluation qualité (recall/précision au seuil IoU 0,5).
- La caméra réelle et le stimulus PC ne font pas partie de la campagne de référence (pas de `t0`, pas de `t5`).

**Matrice de configurations** (tous les formats ne sont pas disponibles partout, donc pas de plan factoriel complet)

| Plateforme             | Formats testés                | Pré-processing | Inférence              | Framework d'inférence                        | Post-processing |
|------------------------|-------------------------------|----------------|------------------------|----------------------------------------------|-----------------|
| Raspberry Pi 4         | FP32, INT8 (FP16 si supporté) | CPU            | CPU                    | ONNX Runtime avec `XNNPACKExecutionProvider` | CPU             |
| Raspberry Pi 5         | FP32, INT8 (FP16 si supporté) | CPU            | CPU                    | ONNX Runtime avec `XNNPACKExecutionProvider` | CPU             |
| Jetson Orin Nano 4 Go  | FP16, INT8 (FP32 en référence)| CPU            | GPU                    | TensorRT                                     | CPU             |

Point à vérifier tôt : la compatibilité de YOLO26n avec chaque chaîne de conversion (export ONNX, éventuelle quantification INT8, moteurs TensorRT). Si un export échoue, noter la configuration comme "non faisable" plutôt que la retirer en silence.


## Variables

**Fixées** : architecture du modèle, dataset et flux rejoué, prétraitement (contrat du modèle, RGB brut par défaut), post-processing et canal d'alerte, profil caméra supposé conforme à l'URDF, nombre de répétitions, boîtier, alimentation de référence, version des logiciels.

**Variées** : plateforme, format numérique (selon la matrice), résolution d'entrée (320 / 640), mode d'alimentation (Jetson : modes `nvpmodel` disponibles pour la variante 4 Go ; Pi : gouverneur fixé), température ambiante (17 / 40 °C), distance de la balle (portée par le dataset).


## Metrics

**Latence** (p50/p95/p99, avec les deux timestamps) : pipeline (`t1` → `t4`) et par phase (`t1→t2`, `t2→t3`, `t3→t4`).
    La latence bout en bout (`t0` → `t5`) n'est pas mesurée dans le mode rejeu hors-ligne.

**Débit** : FPS soutenu sur la fenêtre stabilisée (après warmup), images perdues (images fournies − images traitées).

**Qualité** (mesurée sur le matériel, pas sur le PC d'entraînement) : recall, précision, mAP, perte vs FP32, faux positifs par heure sur les segments sans balle, nombre d'alertes manquées ou en double.

**Énergie** : puissance au repos et en charge, mJ/image = (puissance moyenne en charge × durée) ÷ images traitées.
    Reporter la valeur brute et la valeur nette (repos soustrait).

**Système** : température, fréquence CPU/GPU/accélérateur, RAM maximale, événements de throttling.

**Autonomie** : durée réelle jusqu'à la tension de coupure (phase 4 uniquement).


## Setup

**Alimentation et mesure**
- Phases 1 à 3 : alimentation stabilisée de référence, avec wattmètre en série (USB-C ou DC), même alimentation, mêmes câbles et même port pour tous.
    Échantillonnage de puissance ≥ 10 Hz, enregistré.
- Phase 4 : alimentation réelle par la LiPo 3S (9,0 à 12,6 V), wattmètre entre la batterie et la plateforme.
    Les Raspberry Pi demandent un convertisseur 5 V dont le rendement est inclus dans la mesure.
    Vérifier dans la datasheet la plage d'entrée de la carte J401.
    Prévoir une coupure basse tension (≈ 3,3 V/cellule) pour protéger la batterie et éviter les brownouts, et décharger sous surveillance (sac anti-feu).
- La puissance doit inclure caméra, ventilateur du Jetson et radio éventuelle.

**Plateforme**
- Gouverneur CPU et mode d'alimentation fixés, services inutiles arrêtés, même version d'OS et de bibliothèques, ventilation/dissipation notée pour chaque plateforme.

**Horloges et mesure**
- Les horodatages côté plateforme (`t1` à `t4`) utilisent `time.perf_counter_ns` (horloge monotone). `meta.json` enregistre le couple `perf_counter`/UNIX au début du run ainsi que les bornes de la fenêtre de mesure, ce qui permet d'aligner une trace de wattmètre externe horodatée côté hôte (`power_external.py`).
- La puissance peut provenir des rails sysfs de la cible (`power.csv`, fenêtre `measure`) ou d'un wattmètre externe en série, échantillonné à ≥ 10 Hz et enregistré côté hôte.
- Le mode rejeu hors-ligne ne comporte ni stimulus écran/caméra ni récepteur d'alerte : il n'y a donc pas de biais d'affichage à quantifier.

**Température**
- 17 °C : ambiante de la salle, relevée. 40 °C : enceinte thermique ou boîte chauffée, stabilisée avant le run, avec capteur de température proche de la carte.

**WarmUp**
Stabilisé quand, sur une fenêtre glissante de 60 s :

- Pente de température < 0,5 °C/min ;
- FPS moyen de la fenêtre à ± 2 % de la fenêtre précédente ;
- aucun nouvel événement de throttling thermique (`vcgencmd get_throttled` bit 3) depuis 60 s.


## Measure

Pour chaque run :
1. période au repos optionnelle (`idle_duration_s`) pour la puissance de base ;
2. **warmup** (voir définition ci-dessous), jusqu'à stabilisation ;
3. début de la fenêtre de mesure, horodaté dans `meta.json` (`clock.measure_start_perf_ns`, `clock.measure_start_unix_ns`) ;
4. au moins 2 min de mesure (durée configurable), en rejouant la séquence en boucle. Tous les échantillons bruts sont conservés (`frames.csv`, `telemetry.csv`, `power.csv`).

### Warmup

Le warmup rejoue **la même séquence que la mesure** (jamais au repos, jamais une autre entrée), en boucle, avec la politique "dernière image".
Il recouvre deux transitoires distincts, traités dans une seule boucle d'exécution :
- **Warmup logiciel** (pour la latence) : les premières inférences sont lentes pour des raisons hors régime réel (allocation mémoire, chargement des poids, première compilation de noyaux, init du pipeline, montée en fréquence du gouverneur). On **jette les N premières inférences** de toute analyse de latence. N ≈ 50 à 200 images (ou ~30 s), fixé par plateforme et documenté. Critère : la latence par image ne décroît plus.
- **Warmup thermique** (pour le FPS soutenu et le throttling) : la puce chauffe et le FPS converge vers son régime soutenu. À 40 °C ce régime peut être *throttlé* — c'est voulu, c'est l'objet de la phase 3.

**Critère de stabilisation (identique sur toutes les plateformes et tous les runs)** — stabilisé quand, sur une fenêtre glissante de 60 s :
- pente de température < 0,5 °C/min, **et**
- FPS moyen de la fenêtre à ± 2 % de la fenêtre précédente, **et**
- aucun nouvel événement de throttling thermique (`vcgencmd get_throttled` bit 3, 0x8) depuis 60 s.

Les données du warmup sont **conservées mais taguées "warmup"**.
Elles ne comptent donc pas dans les percentiles de latence ni dans le FPS soutenu, mais servent à l'abaque "FPS et température vs temps" et à prouver que la stabilisation a eu lieu.
Le mJ/image n'intègre que la fenêtre de mesure (à partir du début de mesure horodaté dans `meta.json`), pas le transitoire.

Autres règles :
- Ordre des runs mélangé entre plateformes et configurations pour éviter les biais de dérive (température de la salle, état de la batterie).
- Contrôle de cohérence avant chaque série : somme des latences par phase ≈ latence du pipeline, et nombre d'alertes cohérent avec la vérité terrain.

### Montée en charge (pour contenir la combinatoire)

| Phase                  | Contenu                                                                                                                            | Durée par config. |
|------------------------|------------------------------------------------------------------------------------------------------------------------------------|-------------------|
| 0. Validation          | Modèle entraîné avec le prétraitement de référence (RGB brut pour les poids actuels), exports réussis, qualité vérifiée sur PC puis sur cible, pipeline fonctionnel de bout en bout | n/a               |
| 1. Tri rapide          | Toutes les configurations, 17 °C, 1 run de 3 min : on écarte celles qui dépassent 500 ms ou ratent le seuil de qualité             | 3 min             |
| 2. Caractérisation     | Configurations restantes : 5 répétitions de 10 min, à 17 °C, tous formats et résolutions                                           | 5 × 10 min        |
| 3. Contraintes sévères | Configurations retenues : 40 °C, modes d'alimentation                                                                              | 5 × 10 min        |
| 4. Autonomie réelle    | Finalistes (≈ 2 à 3), sur la LiPo réelle, batterie pleine, jusqu'à la tension de coupure, au moins 2 décharges                     | jusqu'à coupure   |


## Analyze

- 5 répétitions par configuration, résumées en médiane + IQR par l'orchestrateur (`campaign_summary.json`, `summary.json` par run). CDF de la latence, boîtes à moustaches par phase.
- Rejeter toute configuration qui ne passe pas les exigences éliminatoires (voir "Exigences") : latence p95 ≤ 500 ms, qualité sous le seuil, throttling à 40 °C, autonomie < 20 min.
- Construire les abaques listés dans "Goal".
- Lecture inversée : partir des exigences et lister les configurations faisables, avec leur marge sur 200 ms, sur 500 ms et sur 20 min d'autonomie.
- Classer les configurations faisables par énergie/image puis marge de latence, et présenter le front de Pareto. Les critères qualitatifs (complexité de mise en œuvre) départagent à égalité.
- Valider les écarts entre plateformes par la dispersion inter-répétitions : une différence plus petite que l'IQR n'est pas conclusive.


## Report

- Tableau de synthèse : une ligne par configuration, avec statut (faisable / éliminée + raison), latence p95 pipeline, latences par phase (pré, inférence + décodage, post-processing incluant la distance), FPS, recall, mJ/image, autonomie, température max.
- Les abaques.
- Recommandation : plateforme + configuration retenues, avec marges et risques.
- Limites : biais écran/caméra, représentativité du dataset, une seule batterie testée, conditions thermiques simulées.
- Annexes : versions logicielles, paramètres de prétraitement, commandes de conversion, données brutes.
