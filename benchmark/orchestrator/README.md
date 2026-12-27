# `benchmark_orchestrator` — orchestrateur hôte

L'orchestrateur s'exécute sur le PC hôte (Python ≥ 3.13, bibliothèque standard
uniquement, chargement TOML via `tomllib`). Il planifie une campagne, envoie
chaque job à la cible (SSH/rsync ou transport local pour le developpement),
collecte et valide les sorties, puis produit la synthèse de campagne.

Il **n'installe rien** et ne crée aucun environnement : la préparation des venvs
est entièrement assurée par `benchmark/run.sh`.

```text
benchmark/orchestrator/
├── src/benchmark_orchestrator/
│   ├── cli.py                  # commandes run / analyze / energy
│   ├── config.py               # campagnes TOML, cible, extras requis
│   ├── planner.py              # plan déterministe et reprenable
│   ├── transport.py            # local, SSH, SCP, rsync, timeouts
│   ├── collector.py            # validation des schémas, puissance
│   ├── power_external.py       # wattmètre externe aligné sur meta.json
│   └── analysis.py             # agrégats, qualité, énergie, résumés
├── pyproject.toml
└── README.md
```

## Utilisation

Le point d'entrée recommandé est `benchmark/run.sh`, qui valide la campagne,
prépare les venvs avec les extras requis puis appelle l'orchestrateur :

```sh
# Plan seul (déterministe, sans exécution sur la cible)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --dry-run

# Campagne complète sur la cible SSH déclarée dans le TOML
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml

# Même campagne en local (développement / cible montée localement)
./benchmark/run.sh --campaign benchmark/campaigns/raspberry_pi_5/config.toml --local

# Réanalyser une campagne déjà collectée
./benchmark/orchestrator/.venv/bin/python -m benchmark_orchestrator.cli analyze \
    --results-dir benchmark/result/raspberry_pi_5/reference

# Intégrer une trace de wattmètre externe sur un run
./benchmark/orchestrator/.venv/bin/python -m benchmark_orchestrator.cli energy \
    --power wattmetre.csv \
    --meta benchmark/result/.../runs/<job>/meta.json --idle 1.2
```

## Configuration TOML

Une campagne est un unique fichier
`benchmark/campaigns/<plateforme>/config.toml`.

Clés principales :

- `name`, `description`, `source_dir` (défaut `dataset/images/val`), `seed`,
  `repetitions` ;
- `[target]` : `name` (`raspberry_pi_4`, `raspberry_pi_5` ou `jetson_orin`),
  `transport` (`ssh` ou `local`), `host`, `user`, `port`, `remote_dir`,
  `ssh_connect_timeout_s`, `run_timeout_s`, `sync_inputs`, `cleanup_remote`,
  `env`. En `ssh`, `host` et `remote_dir` absolu sont obligatoires. Le nom de
  cible doit correspondre au dossier de campagne ;
- `[run]` : `duration_s`, `warmup_min_iters`, `warmup_max_s`,
  `warmup_require_60s_stable`, `execution_mode`, `deadline_ms`,
  `telemetry_period_s`, `power_period_s`, `log_power`, `save_predictions`,
  `configure_power_mode`, `power_mode`, `governor`, `jetson_clocks`,
  `idle_duration_s`, `p_idle_w` ;
- `[platform]` : `governor` pour les Raspberry Pi, `power_mode` et
  `jetson_clocks` pour la Jetson (les champs réservés à l'autre famille sont
  rejetés) ;
- `[program.defaults.*]` : valeurs par défaut de `preprocess`, `postprocess`,
  `distance`, `alert` ;
- `[[variants]]` : une entrée par configuration à mesurer (`id`, `path`,
  `backend`, `precision`, `device`, `imgsz`, `providers`, `threads`, `half`,
  surcharges éventuelles de `preprocess`, `postprocess`, `distance`, `alert`).

Validations au chargement : champs inconnus rejetés, identifiants de variantes
uniques, backend `hailo` rejeté, backend cohérent avec la plateforme (ONNX CPU
sur Raspberry Pi, TensorRT/GPU pour Jetson), `tensorrt` interdit sur Pi,
`CUDAExecutionProvider` requis pour ONNX sur Jetson. Les chemins de modèles
relatifs sont résolus relativement à `benchmark/runner/` (préfixés par
`benchmark/runner/` dans le `job.json`).

`campaign_python_extras()` déduit de la campagne les extras à installer par
`benchmark/run.sh` : `onnx`, `ultralytics`, `tensorrt` selon les backends des
variantes et `mqtt` pour `to_benchmark` si `alert.mode = "mqtt"`.

## Plan, reprise et résultats

Le plan est écrit dans
`benchmark/result/<target>/<campaign>/campaign_plan.json` après mélange
déterministe par la graine `seed`. Chaque entrée devient un job
`<model_id>__rep<rep>`. Les runs vivent dans
`benchmark/result/<target>/<campaign>/runs/<job_id>/` :

| Fichier             | Contenu                                                        |
|---------------------|----------------------------------------------------------------|
| `job.json`          | Contrat envoyé au runner                                       |
| `frames.csv`        | Mesures par image (`warmup`/`measure`), timestamps `t1` → `t4` |
| `telemetry.csv`     | Température, fréquences, throttling, RAM                       |
| `power.csv`         | Puissance locale sysfs si capteur disponible                   |
| `predictions.jsonl` | Boîtes détectées par image (pour l'évaluation qualité)         |
| `meta.json`         | Versions, plateforme, mode d'alimentation, horloges            |
| `result.json`       | Statut (`ok`/`not_feasible`/`error`), raison, résumé           |
| `summary.json`      | Synthèse par run produite par l'analyse                        |
| `runner.log`        | Journal de transport et de sortie du runner                    |

La commande `run` saute automatiquement les runs déjà terminés `ok` ou
`not_feasible` ; `--force` les rejoue et `--replan` régénère le plan. Un timeout
ou une erreur de transport produit un `result.json` en `error` avec la raison et
le run est rejoué à la reprise suivante. Une campagne terminée écrit
`campaign_summary.json` (médianes, quartiles, min/max par modèle et par
métrique).

Aucun résultat n'est conservé côté cible : tout est rapatrié sous
`benchmark/result/<target>/<campaign>/` côté hôte.

## Transport et énergie

- **SSH** : `ssh`/`scp` avec `BatchMode=yes`, envoi de `job.json`,
  synchronisation rsync limitée à `benchmark/runner`, `benchmark/to_benchmark`,
  `source_dir` (`dataset/images/val`) et au modèle requis (`sync_inputs`),
  exécution de
  `benchmark/runner/.venv/bin/python -m benchmark_runner.<plateforme>` avec
  `timeout`, récupération des sorties même en cas d'échec, nettoyage distant
  optionnel.
- **Local** : appelle `benchmark/runner/.venv/bin/python -m
  benchmark_runner.<plateforme> --job ... --out-dir ...` dans le dépôt.
- **Énergie** : `power.csv` de la cible est intégré sur la fenêtre `measure` ;
  pour un wattmètre externe, `power_external.py` aligne une trace horodatée UNIX
  sur `meta.json` (`clock.run_start_*` et `measure_*`) et calcule énergie totale,
  énergie nette (`p_idle_w`) et mJ/image brut/net.

Le mode de benchmark est le **rejeu hors-ligne seul** du jeu de validation
préchargé en RAM ; aucun stimulus caméra ni récepteur d'alerte `t5` n'est piloté
par l'orchestrateur.
