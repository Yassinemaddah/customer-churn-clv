# Dashboard · Customer Churn & Lifetime Value

Interactive Streamlit dashboard for the project. Five pages (button navigation in the sidebar):

| Page | Content |
|---|---|
| Overview | KPIs, monthly revenue, retention action matrix |
| Churn risk | model comparison, calibration by risk decile, predicted risk by outcome |
| Customer value | BG/NBD and Gamma-Gamma holdout validation, Pareto curves, risk × CLV map, largest margins at risk |
| Targeting simulator | contact rule with adjustable success rate, cost, budget and segments; cumulative gain curve; CSV export |
| Customer lookup | scores and monthly purchase history of any active customer |

All figures come from notebooks 04–07 or are computed live from the scored customers. No generated text.

## Run locally

```bash
pip install -r requirements.txt
python prepare_data.py path/to/notebook/outputs   # needs sales_clean.csv, churn_scores.csv, clv_scores.csv
python -m streamlit run app.py
```

`prepare_data.py` writes three small files to `data/` (customers, monthly totals, monthly revenue per customer).
