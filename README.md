# CO₂ Emissions by Vehicle Design: what actually drives them

Fuel consumption predicts a car's CO₂ almost perfectly, but that is chemistry, not insight. This project builds a **design-only model** using what manufacturers and regulators control (engine, cylinders, transmission, vehicle class, fuel type) and turns it into quantified, defensible levers.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-Optuna-2a78d6) ![statsmodels](https://img.shields.io/badge/statsmodels-VIF-555)

![Case study walk-through](assets/walkthrough.gif)

[Watch the 40-second walk-through (MP4)](assets/walkthrough.mp4): problem, key findings, charts and recommendations.

## TL;DR
- **7,385 vehicles** (Government of Canada fuel-consumption ratings); 6,282 unique specs after de-duplication.
- **Two models, two purposes.** Benchmark *with* fuel consumption: R² 0.993 (circular, shown only as a ceiling). **Design model without it: R² 0.93, MAE 10.9 g/km** on the held-out test split (stacked gradient-boosted trees).
- **It holds on car models it has never seen.** The same Make + Model appears up to 16 times, so a random split flatters the score. Holding out whole Make + Model groups: R² **0.903** (vs 0.925 random 5-fold), MAE 13.2 g/km.
- **Engine Power Index** (engine size × cylinders) is the dominant driver (correlation 0.84 with CO₂; about 63% of XGBoost importance, and the largest Huber coefficient).
- **Transmission effect, honestly sized.** CVTs average 80 g/km less than automatics, but CVTs are mostly small cars. Comparing like with like (same class, fuel and engine band) the gap is **34.8 g/km (about 13%)**, and a linear model holding the same factors constant gives 36.1. The raw figure overstates the effect by more than 2×.
- **Data gap found:** 701 vehicles emit 50+ g/km below their class average; at least 109 are hybrids or eco variants with no powertrain flag, and they include the largest model errors.

## Approach
| Step | What was done |
|---|---|
| Cleaning | Duplicate removal, IQR outlier review (kept genuine high emitters; an `is_extreme` flag is used for EDA only, never as a model feature, because it is derived from CO₂) |
| Multicollinearity | VIF analysis: fuel-consumption columns have VIF in the thousands, so they are excluded from the design model; engineered Engine Power Index, displacement per cylinder, transmission type and gear count |
| Models (11) | Linear, Huber, Ridge, log-target variants, ElasticNet, Random Forest, XGBoost / LightGBM / CatBoost tuned with Optuna, stacking |
| Leakage control | Target encoding and scaling fitted inside each CV fold only; no feature derived from the target |
| Validation | 5-fold CV + held-out test, then **GroupKFold by Make + Model** to test generalisation to unseen car models |
| Causal care | Transmission effect re-estimated within matched strata and with a linear adjustment, instead of a raw average gap |

## Results
| Model | Test R² | Test MAE (g/km) |
|---|---|---|
| **Stacking (RF + XGBoost + LightGBM → Ridge)** | **0.929** | **10.9** |
| LightGBM + target encoding (Optuna) | 0.929 | 11.0 |
| XGBoost + target encoding (Optuna) | 0.928 | 11.0 |
| Random Forest | 0.921 | 11.6 |
| CatBoost (native categoricals) | 0.918 | 11.8 |
| Huber regression (best linear) | 0.810 | 18.4 |
| *Benchmark with fuel consumption (not usable for design)* | *0.993* | *2.9* |

Generalisation (5-fold CV, tuned LightGBM): random folds R² 0.925 / MAE 11.7 → **grouped by Make + Model R² 0.903 / MAE 13.2**.

**Correction (Dec 2026).** An earlier version used `is_extreme`, an IQR flag computed from CO₂ itself, as a model feature (target leakage; XGBoost gave it about 46% importance). It has been removed from every model and the notebook re-run. Test R² moved from 0.930 to 0.929 and grouped R² from 0.905 to 0.903, because Engine Power Index carries most of the same signal, but the feature importances are now trustworthy: XGBoost and Huber agree on the top levers.

![leaderboard](assets/model_leaderboard.png)
![drivers](assets/drivers_xgb_vs_huber.png)

## Recommendations
1. **Engine Power Index as a regulatory metric.** Mainstream vehicles sit far below the performance segment; a threshold around EPI 50 separates them cleanly.
2. **Transmission policy, sized correctly.** After controlling for vehicle class, fuel and engine size, CVT vehicles emit about 35 g/km less than comparable automatics. At ~15,000 km a year, switching 425 vehicles saves about **220 tonnes of CO₂ a year**.
3. **Fleet mix.** SUV-STANDARD averages 84 g/km more than MID-SIZE; class-based incentives move the fleet average without redesigning any car.
4. **Record powertrain type.** The largest prediction errors are untagged hybrids; a mandatory powertrain field would improve both models and policy targeting.

## Repository structure
```
notebooks/co2_emission_design_model.ipynb   # full analysis, executed
assets/                                      # charts used in this README
data/README.md                               # where to get the CSV
requirements.txt
LICENSE
```

## How to run
```bash
pip install -r requirements.txt
# download the CSV into data/ (see data/README.md)
cd notebooks && jupyter nbconvert --execute --to notebook co2_emission_design_model.ipynb
```
The full run with Optuna tuning takes 30–60 minutes on 4 CPU cores. Set `OMP_NUM_THREADS=1` to avoid thread oversubscription during parallel cross-validation.

## Limitations
- One market (Canada); no model year, weight or drive type in the data.
- Matched CVT comparison covers only strata where both transmissions exist.
- Recommendations are directional; a policy decision would need sales-weighted fleet data.
