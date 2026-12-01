# 2026 Chinese GP | Sprint-Informed F1 Race Forecast

Shanghai, March 15, 2026. Australia showed how strongly the simulator could favor clean air and how easily it could understate recovery or tyre strategy. Shanghai gave me a new input before the Grand Prix: a 19-lap Sprint. I used it as an observation about pace, tyre behavior, and traffic, then combined it with qualifying and historical priors.

## Forecast and result

| Driver | Grand Prix grid | Sprint finish | Saved win rank | Saved P(win) | Grand Prix finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| George Russell | P2 | P1 | 1 | 28.6% | P2 |
| Lewis Hamilton | P3 | P3 | 2 | 21.2% | P3 |
| Kimi Antonelli | P1 | P5 | 3 | 12.8% | P1 |
| Charles Leclerc | P4 | P2 | 4 | 12.5% | P4 |

Antonelli won from pole, ahead of Russell and Hamilton. The forecast's three highest-probability drivers made the podium in a different order. The winner was ranked third, and the probability assigned to him gives a one-race log loss of **2.056 nats**. Hamilton's 21.2% was a forecast for Shanghai, where he started and finished third. His Australian 2.5% forecast belongs to a different race, where he started seventh and finished fourth. [Saved forecast](output/prediction_output.txt) · [Official Sprint](https://www.formula1.com/en/results/2026/races/1280/china/sprint-results) · [Official grid](https://www.formula1.com/en/results/2026/races/1280/china/starting-grid) · [Official race result](https://www.formula1.com/en/results/2026/races/1280/china/race-result)

## What changed from Australia

| Stage | Shanghai implementation |
| --- | --- |
| Ingestion | Requests-based Jolpica loaders request 2010 to 2025 Grand Prix data and 2021 to 2025 Sprint history, with local JSON caching. The weekend inputs are encoded in the repo. OpenF1 helpers are available separately. |
| Feature engineering | Sprint position, places gained, pace gap, tyre degradation, and reliability signals join the qualifying, practice, driver, constructor, circuit, and regulation inputs. The training matrix uses proxies or defaults for several of those quantities and does not join the fetched Sprint history into XGBoost training. |
| XGBoost | A 300-tree, depth-five classifier with a positive-class weight of 21 trains with five race-grouped folds and prints their mean ROC AUC and standard deviation. Missing history can trigger synthetic training data. A heuristic path exists if fitting is unavailable. |
| Monte Carlo | 10,000 simulations of 56 laps use Sprint-derived pace and model stops, tyre wear, retirements, rain onset, and safety-car compression. The current DNF summary counts bottom-three finishes as a proxy. It should not be interpreted as a measured retirement probability. |
| Bayesian update | Shanghai and constructor priors are updated with Sprint and grid likelihoods. A Dirichlet draw produces central 90% credible intervals for the Bayesian component. The output places these beside the ensemble scores, which can fall outside those intervals. |
| Ensemble | The mix changes from 35% / 35% / 30% in Australia to **30% XGBoost / 45% Monte Carlo / 25% Bayesian**. The dry path applies reliability and grid adjustments, then blends with the wet scenario using a 25% wet weight. |

[Input loaders](data/) · [Feature matrix](features/engineering.py) · [XGBoost and validation](models/xgboost_model.py) · [Simulation](models/monte_carlo_sim.py) · [Bayesian update](models/bayesian_model.py) · [Ensemble](models/ensemble.py)

## Metrics, artifacts, and limits

Race grouping keeps rows from a particular Grand Prix in one fold. It does not enforce date order or calibrate probabilities. The standalone ReportLab report generator embeds **0.911 ± 0.036 ROC AUC** as text. A fold-by-fold run log and its exact training inputs are absent, so that figure is a historical report claim. The PDF and text forecast are evidence of the published ranking. The older weekend data also contains roster and Sprint-position entries that disagree with Formula 1's official lists.

The pipeline writes model and ensemble scores, CSV and Parquet output, and diagnostic plots. Per-driver simulation summaries include win and podium rates and finishing-position distributions. Additional charts cover Sprint-to-GP relationships, tyre strategy, dry/wet and safety-car scenarios, and projected standings. The SHAP path uses TreeExplainer when available. Some visualization paths generate illustrative values when model outputs are absent, so a chart alone does not verify a measured attribution or effect size.

[Saved PDF](output/china_gp_2026_prediction.pdf) · [Scenario matrix](output/6_scenario_matrix.png) · [Sprint analysis](analysis/sprint_race_analysis.py) · [Standalone report generator](report.py)

## Run locally

```bash
python -m pip install -r requirements.txt
python predict.py
```

The stack uses Python, pandas, NumPy, requests, XGBoost, scikit-learn, SHAP, PyArrow, Matplotlib, and ReportLab. The requirements also list FastF1, SciPy, and Optuna. The entry point uses Jolpica for historical fetching and its own race-specific inputs and tuning settings. Run in a scratch clone to preserve the original outputs. Live history, cache availability, and simulation random draws can change a rerun.

A local smoke test checked the 22-driver feature table, 24 simulations, Bayesian intervals, the dry/wet blend, and the Parquet export using controlled inputs. It did not reproduce the archived AUC or forecast.

The race suggests a direct test for the next iteration: compare the Sprint-informed forecast with a pole-sitter or grid-only baseline on strictly later races. Suzuka replaces the Sprint signals with practice stints, an explicit pace-quality audit, and a circuit-specific blend.

[Previous race: Australia](https://github.com/BasanthPR/2026-australian-gp-prediction) · [Next race: Japan](https://github.com/BasanthPR/2026-japanese-gp-prediction)
