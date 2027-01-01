<h1 align="center">World Cup Prediction ML</h1>

<p align="center">
  <strong>Probabilistic FIFA World Cup forecasting and Monte Carlo tournament simulation.</strong>
</p>

<p align="center">
  Leakage-free walk-forward validation on historical international matches with Elo margin modifiers, xG moving averages, and 100,000-run bracket simulation.
</p>

<p align="center">
  <a href="https://github.com/jorgeflmendes/worldcup-prediction-ml/actions/workflows/tests.yml"><img src="https://github.com/jorgeflmendes/worldcup-prediction-ml/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-15803D" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-20201D" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/Monte%20Carlo-100k%20runs-20201D" alt="100,000 Monte Carlo runs">
</p>

<p align="center">
  <a href="#overview">Overview</a> Â·
  <a href="#performance-benchmark">Benchmarks</a> Â·
  <a href="#2026-world-cup-prediction">2026 forecast</a> Â·
  <a href="#architecture">Architecture</a> Â·
  <a href="#getting-started">Getting started</a>
</p>

> [!WARNING]
> Proprietary raw datasets are intentionally excluded to respect third-party licenses and keep the repository self-contained.

## Overview

`worldcup2026` is a reproducible pre-match football forecasting and tournament simulation framework. It ingests historical international match results, engineers pre-match features (Expected Goals exponential moving averages, head-to-head history, and World Football Elo ratings with goal-margin modifiers), and evaluates models under strict chronological walk-forward validation without temporal data leakage.

## Key features

- **Walk-forward validation** â€” chronological separation of training and evaluation windows with zero future data leakage.
- **Pre-match feature engineering** â€” Exponential Moving Averages (EMA) for tactical match stats, head-to-head history, and World Football Elo ratings with goal-margin multipliers.
- **Gradient boosting models** â€” regularized multiclass `HistGradientBoosting` classifier with early stopping and validation splits, plus optional XGBoost/LightGBM/CatBoost extras.
- **Monte Carlo tournament simulation** â€” full bracket simulation including extra-time logic, fair-play tiebreakers, and 100,000 parallel tournament runs.

## Performance benchmark

Models are evaluated via chronological walk-forward validation on the 2018 and 2022 FIFA World Cups under strict pre-match isolation:

| Metric | `squad_hist_gb` | Poisson Baseline | Rezaei & Samadi (2026) |
| --- | ---: | ---: | ---: |
| **Accuracy (1X2)** | **57.81%** | 55.47% | 54.70% |
| **Ranked Probability Score (RPS)** | **0.2162** | 0.2153 | 0.2090\* |
| **Log Loss** | **1.0358** | 1.0372 | N/A |
| **Multiclass Brier Score** | **0.6153** | 0.6085 | N/A |
| **One-vs-Rest AUC** | **0.6250** | 0.6567 | N/A |

*\*Rezaei & Samadi (2026) report a lower RPS (0.2090), though their published evaluation does not pass strict pre-match temporal isolation on local historical runs.*

## 2026 World Cup prediction

Across 100,000 simulated tournament runs using `squad_hist_gb_classifier` (pre-match knowledge cutoff: **June 10, 2026**):

1. **Spain** â€” **18.3%** title probability (95% CI: 18.0%â€“18.5%)
2. **Argentina** â€” **12.6%** title probability (95% CI: 12.3%â€“12.8%)
3. **France** â€” **8.8%** title probability (95% CI: 8.6%â€“9.0%)

## Architecture

```mermaid
graph TD;
    A[Raw Datasets] --> B[Pipeline Ingestion];
    B --> C(Feature Extraction);
    C -->|Exponential Moving Average| D[Match Stats EMA];
    C -->|Goal Diff Multiplier| E[Elo Engine];
    C -->|H2H Matrix| F[Head-to-Head History];
    D --> G;
    E --> G;
    F --> G{Machine Learning};
    G --> H((Multiclass Classifier));
    H --> I[Monte Carlo Simulator];
    I --> J[Forecast Artifacts];
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries and evaluation constraints.

## Tech stack

- **Python 3.10+** (tested on 3.10â€“3.12)
- **scikit-learn**, **XGBoost**, **LightGBM**
- **pandas**, **NumPy**
- **pytest**

## Repository structure

```text
.
|-- artifacts/        # Curated metrics, forecast, and registry
|-- docs/             # Architecture and security manuals
|-- src/worldcup2026/ # Data pipeline, models, evaluation, and simulation
|-- tests/            # Behavioral and temporal-data unit tests
`-- README.md
```

## Getting started

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jorgeflmendes/worldcup-prediction-ml.git
cd worldcup-prediction-ml
uv sync --all-extras
```

Verify data integrity, run tests, and execute the simulation:

```bash
worldcup2026 verify-data
python -m pytest
worldcup2026 run --simulations 100000
```

*Full reproduction requires internet access for public data fetching and sufficient RAM to parse the `hf_matches_all` historical match tables.*

## Limitations & policy

- Public data is sourced from Wikipedia, Football-Data, ClubElo, and Hugging Face.
- Forecasts model regular 90-minute match outcomes and are intended for statistical analysis only, not automated betting.
- Sparser historical feature coverage in older tournaments (e.g., 2006) limits effective tree depth.

## License

Released under the [MIT License](LICENSE). This project is independent and is not affiliated with or endorsed by FIFA.
