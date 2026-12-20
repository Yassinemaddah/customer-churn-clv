"""Build the light data files used by the dashboard (run once, e.g. in Colab after notebook 07).

Inputs (same folder as the notebooks): sales_clean.csv, churn_scores.csv (notebook 06), clv_scores.csv (notebook 07).
Outputs: data/customers.csv, data/monthly.csv, data/customer_months.csv
"""
import sys
from pathlib import Path
import pandas as pd

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
out = Path(__file__).parent / 'data'
out.mkdir(exist_ok=True)

sales = pd.read_csv(src / 'sales_clean.csv', parse_dates=['InvoiceDate'])
sales['Customer ID'] = sales['Customer ID'].astype(int)
sales['Revenue'] = sales['Quantity'] * sales['Price']
sales['day'] = sales['InvoiceDate'].dt.normalize()
sales['month'] = sales['InvoiceDate'].dt.to_period('M').dt.to_timestamp()

# monthly totals for the whole business
monthly = sales.groupby('month').agg(revenue=('Revenue', 'sum'), customers=('Customer ID', 'nunique'),
                                     invoices=('Invoice', 'nunique'))
monthly.to_csv(out / 'monthly.csv')

# one row per active customer: scores from notebooks 06 and 07 + descriptive history
churn = pd.read_csv(src / 'churn_scores.csv', index_col='Customer ID')
clv = pd.read_csv(src / 'clv_scores.csv', index_col='Customer ID')
hist = sales.groupby('Customer ID').agg(country=('Country', lambda s: s.mode().iat[0]),
                                        first_purchase=('day', 'min'), last_purchase=('day', 'max'),
                                        purchase_days=('day', 'nunique'), total_revenue=('Revenue', 'sum'))
keep_churn = [c for c in ['churn_prob', 'churn', 'value_90', 'contact'] if c in churn.columns]
keep_clv = [c for c in ['p_alive', 'revenue_90', 'clv_12m', 'margin_at_risk', 'segment'] if c in clv.columns]
customers = churn[keep_churn].join(clv[keep_clv], how='inner').join(hist, how='left')
customers.round(4).to_csv(out / 'customers.csv')

# monthly revenue per active customer (for the customer page)
cm = (sales[sales['Customer ID'].isin(customers.index)]
      .groupby(['Customer ID', 'month'])['Revenue'].sum().round(2).reset_index())
cm.to_csv(out / 'customer_months.csv', index=False)
print(f'customers: {len(customers):,} | months: {len(monthly)} | customer-months: {len(cm):,}')
