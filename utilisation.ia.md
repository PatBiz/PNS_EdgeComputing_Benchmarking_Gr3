# Utilisation d'IA pour la génération des scripts

## Contexte

Les scripts de benchmarking Jetson Orin Nano initialement développés avec
l'assistance de Claude (Anthropic) — génération de moteurs TensorRT, lancement
des benchmarks, matrices de configuration — ont été intégrés et adaptés à la
nouvelle architecture du dépôt (`benchmark/orchestrator`, `benchmark/runner`,
`benchmark/to_benchmark`).

## Processus de développement

### Étape 1 : exploration et tests manuels
- Les fonctions, commandes et approches ont d'abord été sélectionnées,
  paramétrées et testées à la main sur la Jetson Orin Nano.
- Vérification de la faisabilité et du bon fonctionnement de chaque étape.
- Identification des dépendances JetPack/TensorRT/PyTorch nécessaires.

### Étape 2 : fourniture à Claude
- Une fois les commandes validées et fonctionnelles, la suite complète a été
  fournie à Claude.
- Spécification des exigences pour chaque script (structure, fonctionnalités,
  messages informatifs).

### Étape 3 : génération et intégration
Claude a rédigé et structuré les scripts et configurations initiaux :
- génération des fichiers TensorRT `.engine` via Ultralytics et `trtexec` ;
- lancement des benchmarks Jetson CPU / GPU / TensorRT ;
- matrices de configuration JSON associées.

Lors de l'intégration sur `chore/repo-cleanup`, ces éléments ont été adaptés :
- la génération des `.engine` est désormais réalisée par le préflight du runner
  Jetson (`benchmark_runner/jetson_orin/tensorrt.py`) si le moteur est absent ;
- les configurations Jetson sont portées par
  `benchmark/campaigns/jetson_orin/config.toml` (variantes TensorRT) ;
- le lancement passe par `benchmark/run.sh` et l'orchestrateur ;
- les résultats historiques et les scripts racine obsolètes n'ont pas été
  conservés ;
- le support INT8 reste à faire et est documenté dans `TODO.md`.

## Résultat

- Génération/préparation des moteurs TensorRT intégrée au runner, testée sans
  GPU au moyen de mocks.
- Documentation des prérequis Jetson/TensorRT dans `benchmark/runner/README.md`
  et `benchmark/README.md`.
- Prérequis et étapes pour un support INT8 réel listés dans `TODO.md`.

## Notes pour le rapport

Cette approche collaborative (test manuel → formalisation avec IA, puis
intégration dans l'architecture du benchmark) a permis de capturer les étapes
nécessaires au benchmarking sur Jetson sans supposition sur des détails
matériels.
