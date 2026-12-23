# Square One — IITG.ai Freshers Recruitment

- **Name:** Tanush Kasbe
- **IITG Roll Number:** 260102255

## Task 1: Chess Elo Prediction

### Approach
1. **EDA & Data Cleaning:** Audited dtypes, missing values, and column anomalies across `train.csv` and `test.csv`. Removed 1,500 duplicate `game_id` rows from train, stripped `?` suffixes and filtered Elo outliers to 800–1800, normalized 22 raw `result` formats (reconstructing missing checkmate outcomes from `#`), parsed `time_control` into standard categories plus base/increment seconds, and computed exact `ply_count` and move counts from `moves_uci`.
2. **Feature Engineering:** Extracted 82 tabular chess features from `moves_san`, `moves_uci`, game phases, and time controls, plus leak-free 5-fold out-of-fold TF-IDF + Ridge encodings for side-tagged SAN moves, turn-tagged openings, and side-tagged UCI moves.
3. **Validation & Modeling:** Evaluated models on a leak-free 80/20 split (`random_state=0`) with post-split scaling, selecting `HistGradientBoostingRegressor(loss='absolute_error')` to optimize MAE directly.

### Results (Overall MAE)
| Model | Validation MAE |
| :--- | :---: |
| Linear Regression (82 tabular features) | 209.54 |
| `MLPRegressor` Neural Network (64→32 ReLU, Adam) | 206.47 |
| Standalone Opening TF-IDF + Ridge | 194.28 |
| Standalone UCI TF-IDF + Ridge | 180.31 |
| Standalone SAN TF-IDF + Ridge | 180.24 |
| **Final `HistGradientBoostingRegressor` (MAE)** | **164.67** (Train: 153.51) |

- **Kaggle Public Leaderboard MAE:** `165.89899`

### How to Reproduce
1. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `task1/data/`.
2. Install dependencies: `pip install -r task1/requirements.txt`
3. Open `task1/solution.ipynb` and run all cells top to bottom to generate `submission.csv` (14,732 rows).