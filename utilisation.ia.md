# Utilisation d'IA pour la génération des scripts

## Contexte

Les scripts de benchmarking (`generate_tensorrt_engines.py`, `generate_tensorrt_engines.sh`, `run_jetson_benchmark.sh`) ainsi que les fichiers de configuration JSON ont été développés avec l'assistance de Claude (Anthropic).

## Processus de développement

### Étape 1: Exploration et test manuel
- Les fonctions, commandes et approches ont d'abord été **sélectionnées et paramétrées** et **testées à la main** directement sur la Jetson Orin Nano
- Vérification de la faisabilité et du bon fonctionnement de chaque étape
- Identification des dépendances et des configurations nécessaires

### Étape 2: Fourniture à Claude
- Une fois les commandes validées et testées et fonctionnels, la suite complète a été fournie à Claude
- Spécification des exigences pour chaque script (structure, fonctionnalités, messages informatifs)

### Étape 3: Génération des scripts
Claude a rédigé et structuré les fichiers suivants de manière propre et dédiée:
- **`generate_tensorrt_engines.py`**: Script Python pour générer les fichiers TensorRT .engine
- **`generate_tensorrt_engines.sh`**: Script shell pour l'alternative de génération via trtexec
- **`run_jetson_benchmark.sh`**: Script principal de lancement des benchmarks avec menu interactif
- **`benchmark/configs/benchmark_matrix_*.json`**: Fichiers de configuration pour les différents backends

## Résultat

Les scripts sont:
- ✅ Bien structurés et faciles à maintenir
- ✅ Documentés avec des commentaires clairs
- ✅ Testés et validés sur la Jetson Orin Nano
- ✅ Prêts pour la réutilisation et la reproductibilité

## Notes pour le rapport
 
Cette approche collaborative (test manuel → formalisation avec IA) a permis de créer des scripts robustes qui capturent exactement les étapes nécessaires pour le benchmarking sur Jetson, sans supposition sur des détails qui auraient pu être erronés.
