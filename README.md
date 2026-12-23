# Premier League predictor

Win, draw and loss probabilities for every Premier League match, updated daily, with a public record of how the predictions did.

**Site:** https://rafizrayhan.github.io/epl-predictor

## How it works

- **Model:** Dixon-Coles goals model fitted on 70% goals and 30% shots on target. A match loses half its weight after 365 days.
- **Settings** (half-life, shot share, ridge penalty) were chosen on 2018/19 to 2020/21 and are the same for every season shown on the site. One exception to a clean test: a lower starting rating for promoted teams helped slightly on those seasons, but was dropped after it did not help on 2021/22 to 2025/26. The backtest below is therefore not a fully untouched test.
- **Locking:** each run saves a prediction for every remaining match in `data/snapshots`. The last one saved before match day is the one scored. The commit history shows when each was made.
- **Benchmark:** average bookmaker odds with the margin removed.
- **Table:** 10,000 simulations of the remaining matches, including uncertainty in the team ratings.

## Backtest

Each match is predicted using only earlier matches.

| Season | Accuracy | Bookmakers | Brier score | Bookmakers | Average rates |
|---|---|---|---|---|---|
| 2021/22 | 55.0% | 57.9% | 0.564 | 0.554 | 0.648 |
| 2022/23 | 53.2% | 56.1% | 0.596 | 0.574 | 0.639 |
| 2023/24 | 58.7% | 58.9% | 0.544 | 0.533 | 0.638 |
| 2024/25 | 52.4% | 54.2% | 0.590 | 0.579 | 0.657 |
| 2025/26 | 48.7% | 49.5% | 0.614 | 0.610 | 0.656 |

The bookmakers were better in all five seasons. The model is well ahead of simple averages, not ahead of the market.

## Limits

The model does not know about injuries, suspensions, transfers, managers or line-ups. It almost never picks a draw. It is not betting advice.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Downloads data, fits the model, saves predictions, builds the site data |
| `docs/index.html` | The website |
| `.github/workflows/update.yml` | Runs everything daily |
| `tests/test_locking.py` | Checks that predictions cannot change after match day |

Data: [football-data.co.uk](https://www.football-data.co.uk) for results, shots and odds, [openfootball](https://github.com/openfootball) for the fixture list.
