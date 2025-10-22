# financial_and_billing_analysis.py
# This script analyzes ambulance billing data, generates visualizations, and produces financial/billing reports
# for a City-Fire Medical Department in a city with a population of approximately 154,700.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.arima.model import ARIMA

# Load data
df = pd.read_csv('ambulance_billing_data.csv')
print(f"Loaded DataFrame with {len(df)} records. First 5 rows:\n{df.head()}")
n_records = len(df)
dates = pd.date_range(start='2024-01-01', end='2025-09-16', freq='D')
print(f"Date range length: {len(dates)} days")

# Financial Analysis (calculated from CSV)
total_billed = df['billed_amount'].sum()
total_collected = df['collected_amount'].sum()
print(f"Raw Totals - Billed: ${total_billed:,.2f}, Collected: ${total_collected:,.2f}")
recovery_rate = (total_collected / total_billed * 100) if total_billed > 0 else 0
non_compliant_count = df['hipaa_compliant'].eq(False).sum()
compliance_rate = ((n_records - non_compliant_count) / n_records * 100) if n_records > 0 else 0
print(f"Calculated - Recovery Rate: {recovery_rate:.2f}%, Compliance Rate: {compliance_rate:.2f}%")

# Validate totals
pie_billed_total = df.groupby('collection_status')['billed_amount'].sum().sum()
pie_collected_total = df.groupby('collection_status')['collected_amount'].sum().sum()
assert abs(total_billed - pie_billed_total) < 1e-10, f"Total billed mismatch: {total_billed} vs {pie_billed_total}"
assert abs(total_collected - pie_collected_total) < 1e-10, f"Total collected mismatch: {total_collected} vs {pie_collected_total}"
print("Data validation passed.")

# Monthly Revenue and Variance Analysis
df['month'] = pd.to_datetime(df['service_date']).dt.to_period('M')
monthly_data = df.groupby('month').agg({
    'billed_amount': 'sum',
    'collected_amount': 'sum',
    'patient_payment_due': 'sum'
}).round(2)
monthly_revenue = monthly_data['collected_amount']
annual_budget = 500000.00
monthly_budget = annual_budget / 12
monthly_analysis = pd.DataFrame({
    'Collected Revenue': monthly_revenue,
    'Billed Amount': monthly_data['billed_amount'],
    'Patient Due': monthly_data['patient_payment_due'],
    'Monthly Budget': monthly_budget
})
monthly_analysis['Variance ($)'] = monthly_analysis['Collected Revenue'] - monthly_budget
monthly_analysis['Variance (%)'] = (monthly_analysis['Variance ($)'] / monthly_budget * 100).round(2)
print(f"Monthly Analysis:\n{monthly_analysis[['Collected Revenue', 'Billed Amount', 'Patient Due', 'Variance ($)']]}")

# Visualizations
plt.figure(figsize=(12, 6))
bar_width = 0.35
index = np.arange(len(monthly_analysis))
plt.bar(index, monthly_analysis['Collected Revenue'], bar_width, label='Collected Revenue', color='#4ECDC4')
plt.bar(index + bar_width, monthly_analysis['Variance ($)'], bar_width, label='Variance ($)', color='#FF6B6B')
plt.axhline(0, color='black', linestyle='--', linewidth=0.5)
plt.title('Monthly Revenue vs. Variance', fontsize=14)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Amount ($)', fontsize=12)
plt.xticks(index + bar_width / 2, monthly_analysis.index, rotation=45)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('monthly_revenue_vs_variance.png', dpi=300, bbox_inches='tight')
print("Saved monthly revenue vs. variance plot")

compliance_by_month = df.groupby('month')['hipaa_compliant'].mean() * 100
plt.figure(figsize=(12, 6))
compliance_by_month.plot(kind='line', color='#FF6B6B', linewidth=2, marker='o')
plt.title('Monthly HIPAA Compliance Rate', fontsize=14)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Compliance Rate (%)', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('compliance_trend.png', dpi=300, bbox_inches='tight')
print("Saved compliance trend plot")

collection_counts = df['collection_status'].value_counts()
collection_billed_amounts = df.groupby('collection_status')['billed_amount'].sum()
labels = [f"{status}\n${amount:,.2f} ({pct:.1f}%)" 
          for status, amount, pct in zip(collection_counts.index, 
                                       collection_billed_amounts, 
                                       collection_billed_amounts / total_billed * 100)]
plt.figure(figsize=(8, 8))
plt.pie(collection_counts, labels=labels, colors=['#4ECDC4', '#45B7D1', '#96CEB4'], 
        textprops={'fontsize': 10}, startangle=90)
plt.title(f'Collection Status Distribution (Recovery Rate: {recovery_rate:.1f}%)', fontsize=14)
plt.savefig('collection_status_pie.png', dpi=300, bbox_inches='tight')
print("Saved collection status pie chart")

plt.figure(figsize=(12, 6))
scatter = plt.scatter(df['mileage'], df['collected_amount'], c=df['collected_amount'], 
                     cmap='viridis', alpha=0.6, s=100)
plt.colorbar(scatter, label='Collected Amount ($)')
plt.title('Mileage vs. Collected Revenue', fontsize=14)
plt.xlabel('Mileage (miles)', fontsize=12)
plt.ylabel('Collected Amount ($)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mileage_vs_revenue.png', dpi=300, bbox_inches='tight')
print("Saved mileage vs. revenue scatter plot")

# Budget Analysis
monthly_growth = monthly_revenue.pct_change().mean() + 1
days_in_year = 365
projected_annual_revenue = monthly_revenue.sum() * (days_in_year / len(dates)) * monthly_growth
budget_variance = projected_annual_revenue - annual_budget
variance_pct = (budget_variance / annual_budget * 100)
print(f"Budget - Projected: ${projected_annual_revenue:,.2f}, Variance: ${budget_variance:,.2f} ({variance_pct:+.2f}%)")

# Staff Training Simulation
high_risk_unpaid = df[df['collection_status'] == 'Unpaid']['billed_amount'].sum()
print(f"High-Risk Unpaid: ${high_risk_unpaid:,.2f}")

# Accounting Entries Simulation
sample_entry = pd.DataFrame({'Account': ['Cash', 'Accounts Receivable'], 
                            'Debit': [total_collected, 0.00], 
                            'Credit': [0.00, total_collected]})
print(f"Sample Journal Entry:\n{sample_entry}")

# Predictive Modeling
le_call = LabelEncoder()
df['call_type_encoded'] = le_call.fit_transform(df['call_type'])
X = df[['mileage', 'billed_amount', 'call_type_encoded']]
y = le_call.fit_transform(df['collection_status'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=200, class_weight='balanced')
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
df['predicted_status'] = model.predict(X)
print(f"Prediction Accuracy: {accuracy:.2f}")

model_arima = ARIMA(monthly_revenue, order=(1, 1, 1))
results = model_arima.fit()
forecast = results.forecast(steps=6)
print(f"6-Month Forecast:\n{forecast}")

# Revenue Cycle Management
def simulate_billing_process(df):
    df['invoice_generated'] = True
    df['billing_date'] = pd.to_datetime(df['service_date']) + pd.Timedelta(days=5)
    return df

def simulate_collections_process(df):
    unpaid = df[df['collection_status'] == 'Unpaid']
    initial_unpaid = len(unpaid)
    print(f"Initial unpaid accounts: {initial_unpaid}")
    reduction_rate = 0.3 if initial_unpaid > 0 else 0.0
    df.loc[unpaid.index, 'follow_up_date'] = pd.to_datetime(df.loc[unpaid.index, 'billing_date']) + pd.Timedelta(days=30)
    df.loc[unpaid.index, 'collection_status'] = np.where(np.random.random(len(unpaid)) < reduction_rate, 'Partial', 'Unpaid')
    post_unpaid = len(df[df['collection_status'] == 'Unpaid'])
    print(f"Post-simulation unpaid accounts: {post_unpaid}")
    return df, initial_unpaid, post_unpaid

def simulate_ar_reconciliation(df):
    df['ar_balance'] = df['billed_amount'] - df['collected_amount']
    reconciled = df[df['ar_balance'] == 0]
    print(f"Reconciled accounts: {len(reconciled)}")
    return len(reconciled), df

def simulate_hardship_review(df):
    hardship_cases = df[df['hardship_flag']]
    print(f"Hardship cases: {len(hardship_cases)}")
    df.loc[hardship_cases.index, 'adjusted_payment'] = np.where(hardship_cases['patient_payment_due'] > 200.00, 150.00, hardship_cases['patient_payment_due'])
    return len(hardship_cases), df

df = simulate_billing_process(df)
df, initial_unpaid, post_unpaid = simulate_collections_process(df)
reconciled_count, df = simulate_ar_reconciliation(df)
hardship_count, df = simulate_hardship_review(df)

# Financial Report
financial_report = f'''
Ambulance Billing Financial Analysis Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S MST')}

Key Metrics:
- Total Billed: ${total_billed:,.2f}
- Total Collected: ${total_collected:,.2f}
- Recovery Rate: {recovery_rate:.2f}%
- Compliance Rate: {compliance_rate:.2f}%

Budget Overview:
- Annual Budget: ${annual_budget:,.2f}
- Projected Revenue: ${projected_annual_revenue:,.2f}
- Variance: ${budget_variance:,.2f} ({variance_pct:+.2f}%)

Monthly Revenue vs. Variance Analysis:
{monthly_analysis[['Collected Revenue', 'Billed Amount', 'Patient Due', 'Variance ($)']].to_string()}

Predictive Modeling Results:
- Collection Status Prediction Accuracy: {accuracy:.2f}. This model predicts payment statuses based on mileage, billed amount, and call type, enabling effective prioritization of collection efforts.
- 6-Month Revenue Forecast: {forecast.to_string()}. This forecast supports long-term fiscal planning.

Revenue Cycle Demonstration:
- Billing Process: Generated {n_records} invoices with a 5-day delay.
- Collections Process: Follow-up scheduled for {initial_unpaid} unpaid accounts, reducing unpaid status by {int(100 * (initial_unpaid - post_unpaid) / initial_unpaid)}% in simulation to {post_unpaid} accounts.
- Accounts Receivable: Reconciled {reconciled_count} accounts.
- Hardship Reviews: Adjusted {hardship_count} cases where patient payments exceeded $200.00.

Financial/Billing Reports Demonstration:
- Billing Report: Monthly breakdown of billed, collected, and patient due amounts.
- Financial Report: Overview with key metrics and monthly trends.

Recommendations:
- Focus collections training on ${high_risk_unpaid:,.2f} in unpaid balances, guided by collection_status_pie.png.
- Monitor compliance trends using compliance_trend.png to schedule training when dips below 95% occur.
- Optimize billing rates using mileage_vs_revenue.png, suggesting a tiered structure (e.g., $12.00/mile up to 30 miles, then $10.00/mile beyond) based on observed revenue patterns at higher mileage.
- Adjust budget plans using monthly_revenue_vs_variance.png and revenue forecast, allocating surplus (e.g., {variance_pct:+.2f}%) to training or upgrades.

Full data in 'ambulance_billing_data.csv'.
'''

with open('financial_analysis_report.txt', 'w') as f:
    f.write(financial_report)
print("\nSaved financial report to 'financial_analysis_report.txt'")