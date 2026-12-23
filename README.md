# Premier League predictor

Win, draw and loss probabilities for every Premier League match, updated daily, with a public record of how the predictions did.

**Site:** https://rafizrayhan.github.io/epl-predictor

## How it works

- **Model:** Dixon-Coles goals model fitted on 70% goals and 30% shots on target. A match loses half its weight after 365 days.
- **Settings** were chosen on 2018/19 to 2020/21 and left unchanged for every season shown on the site.
- **Locking:** each run saves a prediction for every remaining match in `data/snapshots`. The last one saved before match day is the one scored. The commit history shows when each was made.
- **Benchmark:** average bookmaker odds with the margin removed.
- **Table:** 10,000 simulations of the remaining matches, including uncertainty in the team ratings.

## Backtest

Each match is predicted using only earlier matches.

| Season | Accuracy | Brier score | Brier, average rates |
|---|---|---|---|
| 2021/22 | 55.0% | 0.564 | 0.648 |
| 2022/23 | 53.2% | 0.596 | 0.639 |
| 2023/24 | 58.7% | 0.544 | 0.638 |
| 2024/25 | 52.4% | 0.590 | 0.657 |
| 2025/26 | 48.7% | 0.614 | 0.656 |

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
