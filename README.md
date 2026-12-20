# Customer Churn & Lifetime Value

**Which customers of an online retailer are about to stop buying, how much are they worth, and who should the retention budget go to?**

End-to-end analysis of two years of real transactions (UCI *Online Retail II*, a UK online gift wholesaler, Dec 2009 – Dec 2011): data cleaning, a behavioural churn definition, survival analysis, a difference-in-differences study, churn models, probabilistic customer lifetime value (BG/NBD + Gamma-Gamma) and a cost-based targeting rule. An interactive Streamlit dashboard shows the results.

![Retention action matrix](figures/action_matrix.png)

---

## Key results

| | |
|---|---|
| Data | 1,067,371 raw rows → 776,577 clean sales lines, 5,852 customers |
| Churn definition | no purchase in the 90 days after the cutoff (10 Sep 2011) · 4,301 active customers · churn rate **49.2%** |
| Best churn model | logistic regression with a tenure spline · test AUC **0.769** [0.738 – 0.800] · Brier 0.195 (CV 0.191) |
| Gradient boosting | XGBoost 0.773, LightGBM 0.774 (CV AUC): no significant gain over the logit (corrected resampled t-test) |
| Customer value | 12-month margin CLV **£1.91M**, of which **£406k (21.2%) at risk** |
| Targeting | CLV rule contacts 3,691 customers for an expected net gain of **£39,171** · with 250 contacts it earns **+49%** vs the churn-model rule and **11×** a churn-probability-only ranking |

---

## Project structure

```
customer-churn-clv/
├── notebooks/
│   ├── 01_data_collection.ipynb        download from UCI, Excel → Parquet
│   ├── 02_data_cleaning.ipynb          missing IDs, duplicates, non-products, returns, outliers
│   ├── 03_churn_definition.ipynb       purchase gaps, 60/90/120-day sensitivity, target variable
│   ├── 04_feature_engineering.ipynb    RFM, returns, purchase rhythm, trend, VIF selection
│   ├── 05_survival_did.ipynb           Kaplan-Meier, Cox, AFT, Tobit, difference-in-differences
│   ├── 06_churn_models.ipynb           logit, spline, XGBoost, LightGBM, calibration, targeting
│   └── 07_customer_lifetime_value.ipynb BG/NBD, Gamma-Gamma, CLV, budget and sensitivity
├── sql/                                star schema and analytical queries
├── dashboard/                          Streamlit app (5 pages)
├── figures/                            main charts
├── data/                               not versioned (see data/README.md)
└── requirements.txt
```

---

## Method and findings

### 1 · Data and cleaning (01 – 02)
The two Excel sheets (2009-10 and 2010-11) are merged into one Parquet file. Cleaning steps, each with its row count in the notebook: rows without a customer ID, exact duplicates, non-product codes (postage, fees, adjustments), zero prices, cancellations split into a separate returns table, two pairs of erroneous invoices, and an outlier flag on log revenue (3 × IQR) kept as a variable rather than deleted.

### 2 · Churn definition (03)
There are no subscriptions, so churn is defined from behaviour. The median gap between two orders is 32 days (80th percentile: 89 days). The churn rate is 63.0% with a 60-day window, 56.5% with 90 days and 53.1% with 120 days; the 90-day window is kept. Only customers who bought in the 12 months before the cutoff are scored (4,301 of 5,256), which gives a churn rate of 49.2%.

### 3 · Features (04)
RFM, returns, purchase rhythm (average gap, how overdue a customer is versus their own rhythm), spending trend 2011 vs 2010, basket composition, Christmas share, country. Skewed variables are log-transformed; correlated pairs are removed with Spearman correlations and the VIF. **16 features, max VIF 8.4.**

### 4 · Survival analysis and causal inference (05)
- **Kaplan-Meier:** S(90) = 0.492, median time to the next order 86.9 days. Single-visit vs repeat customers: log-rank χ² = 262.5.
- **Cox model:** C-index 0.710. One variable violates proportional hazards → stratified Cox, hazard ratios change by less than 0.02.
- **AFT:** Weibull has the best AIC (shape k = 1.044). Backtest of the extrapolation: MAE 4.9 points.
- **Tobit** coded by hand (maximum likelihood) matches *lifelines* to 4 decimals.
- **Difference-in-differences** around the UK VAT increase of January 2011 (UK vs non-UK customers): TWFE −6.5 points, doubly robust PSM-DiD **−3.4 points per month (p = 0.009)**, placebo test null. The drop is robust across estimators, but it cannot be attributed to VAT alone.

![Kaplan-Meier by group](figures/km_groups.png)

### 5 · Churn models (06)
Train / test split 3,440 / 861, stratified. A tenure spline improves the logit (CV AUC 0.770 → 0.778, p < 0.0001). XGBoost and LightGBM do not beat it significantly, so the interpretable model is kept.

| Check | Result |
|---|---|
| Test AUC | 0.769 [0.738 – 0.800] · XGBoost 0.780 on the same test set, DeLong test: p = 0.089 (not significant at 5%) |
| Calibration | Brier 0.195 on the test set (0.191 in CV), deciles on the diagonal |
| Out-of-time (model trained on the June cohort, scored on September) | AUC 0.769 |
| Decision rule | expected-value threshold: +£11,009 vs −£2,677 with a 0.5 threshold |

![Model comparison](figures/cv_model_comparison.png)
![Churn drivers](figures/churn_drivers.png)

### 6 · Customer lifetime value and targeting (07)
- **BG/NBD** fitted on a calibration period and checked on a 90-day holdout never seen by the model. A seasonal factor estimated on a fixed cohort (1.234) corrects the under-prediction (−24% → −6%) without leaking holdout information.
- **Gamma-Gamma** for spend per purchase (q = 3.54; weak spend–frequency correlation, Pearson 0.14). Holdout check: +0.7% error for customers with one repeat purchase, −16.7% for 8+.
- **CLV** over 12 months with a 30% margin and a 1% monthly discount rate: £1.91M in total. Risk is spread out: the 10% most exposed customers hold only 24.1% of the margin at risk.
- **Targeting rule:** contact a customer if P(churn) × share saved × CLV > contact cost (Elkan, 2001). Only the ratio cost / share saved changes who is selected; a sensitivity grid shows the full range.

![Budget and sensitivity](figures/clv_budget_sensitivity.png)
![Value and risk](figures/clv_risk.png)

---

## Dashboard

```bash
cd dashboard
pip install -r requirements.txt
python prepare_data.py path/to/notebook/outputs   # needs sales_clean.csv, churn_scores.csv, clv_scores.csv
python -m streamlit run app.py
```

Pages: Overview · Churn risk · Customer value · Targeting simulator · Customer lookup. Every number comes from the notebooks or is computed live from the scored customers.

---

## Reproduce

1. Open the notebooks in Google Colab (they mount Google Drive) or run them locally (they then use a `data/` folder).
2. Run them in order, 01 → 07. Notebook 01 downloads the data from UCI; each notebook saves the files the next one needs.
3. `pip install -r requirements.txt` for a local run.

---

## Limitations

- **No experiment.** The share of churners saved by a contact (20% in the baseline) is an assumption, not an estimate. Measuring it needs an A/B test or uplift modelling (Radcliffe & Surry, 2011); the sensitivity grid shows how the decision changes with it.
- **Margin assumed at 30%** (no cost data in the dataset).
- The DiD result is an association around the VAT change, not a clean causal effect of VAT.
- One retailer, one country, 2009–2011: the numbers do not transfer as such to other businesses.

---

## References

- Chen, D. (2019). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
- Fader, P., Hardie, B., & Lee, K. L. (2005). "Counting your customers" the easy way: An alternative to the Pareto/NBD model. *Marketing Science*, 24(2), 275–284.
- Fader, P., & Hardie, B. (2013). The Gamma-Gamma model of monetary value.
- Elkan, C. (2001). The foundations of cost-sensitive learning. *IJCAI*.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated ROC curves. *Biometrics*, 44(3), 837–845.
- Radcliffe, N. J., & Surry, P. D. (2011). Real-world uplift modelling with significance-based uplift trees.

---

**Yassine Maddah** · Data Scientist / Econometrician · [GitHub](https://github.com/Yassinemaddah)
