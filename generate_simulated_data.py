# generate_simulated_data.py
# Generates simulated ambulance billing data for a city with ~154,700 population, 18-20% elderly,
# compact geography (5-50 miles), and median income ~$80,000-$85,000, with structured patterns.

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Parameters
start_date = datetime(2024, 1, 1)
end_date = datetime(2025, 9, 16)
days = (end_date - start_date).days
n_records = 1000
population = 154700
elderly_ratio = 0.19  # 19% elderly
elderly_pop = int(population * elderly_ratio)
median_income = 82500

# Seasonal call volume factors (higher in winter/summer)
seasonal_factors = {
    1: 1.2, 2: 1.2,  # January, February (winter peak)
    3: 1.0, 4: 0.9, 5: 0.9,  # Spring dip
    6: 1.0, 7: 1.1, 8: 1.1,  # Summer peak
    9: 1.0, 10: 1.0, 11: 1.0, 12: 1.0  # Fall average
}

# Call type distribution (base and elderly-adjusted)
call_types = ['Basic Life Support', 'Advanced Life Support', 'Transport']
base_weights = [0.35, 0.45, 0.20]  # ALS higher due to elderly
elderly_weights = [0.30, 0.55, 0.15]

# Mileage distribution (compact urban, mode 10-15 miles)
def generate_mileage(month):
    base_mileage = np.random.triangular(5, 15, 50)  # Peak at 15 miles
    # Slight increase in mileage in winter (e.g., rural edge trips)
    seasonal_adjust = 1.0 + (0.1 if month in [1, 2, 12] else 0.0)
    return round(min(max(base_mileage * seasonal_adjust, 5), 50))

# Billed amount calculation
billed_base = {'Basic Life Support': 660, 'Advanced Life Support': 1010, 'Transport': 460}
mileage_rate = 12.0  # $12/mile up to 30, then $10/mile
def generate_billed_amount(call_type, mileage):
    base = billed_base[call_type]
    mileage_cost = mileage_rate * min(mileage, 30) + 10 * max(mileage - 30, 0)
    return round(base + mileage_cost)

# Payment generation with structured collection status
def generate_payments(billed_amount, is_elderly, month):
    # Insurance coverage (higher in wealthier months, lower for elderly)
    income_factor = 1.0 + (0.05 if month in [3, 4] else -0.05 if month in [1, 2] else 0.0)  # Post-tax vs. winter
    insurance_coverage = 0.65 * income_factor if is_elderly else np.clip(0.55 * income_factor + np.random.uniform(-0.05, 0.05), 0.5, 0.7)
    insurance_payment = round(billed_amount * insurance_coverage)
    patient_due = billed_amount - insurance_payment
    
    # Collection probability (adjusted by season, elderly, hardship)
    base_rate = 0.85 if is_elderly else 0.75
    seasonal_adjust = 1.0 + (0.05 if month in [3, 4] else -0.05 if month in [1, 2] else 0.0)  # Better in spring
    hardship_factor = 0.7 if is_elderly else 0.8
    collection_rate = base_rate * seasonal_adjust * hardship_factor + np.random.uniform(-0.1, 0.1)
    collected_amount = round(insurance_payment + patient_due * max(min(collection_rate, 1.0), 0.0))
    
    # Target distribution: 72% Paid, 18% Partial, 10% Unpaid
    target_probs = {'Paid': 0.72, 'Partial': 0.18, 'Unpaid': 0.10}
    if is_elderly:
        target_probs['Unpaid'] += 0.05
        target_probs['Paid'] -= 0.03
        target_probs['Partial'] -= 0.02
    target_probs = {k: v / sum(target_probs.values()) for k, v in target_probs.items()}
    collection_status = np.random.choice(list(target_probs.keys()), p=list(target_probs.values()))
    
    # Adjust collected_amount based on status
    if collection_status == 'Unpaid':
        collected_amount = 0
    elif collection_status == 'Partial':
        collected_amount = round(collected_amount * np.random.uniform(0.3, 0.7))
    else:  # Paid
        collected_amount = min(billed_amount, round(collected_amount * 1.1))
    
    return insurance_payment, patient_due, collected_amount, collection_status

# Hardship and HIPAA compliance
def generate_hardship_and_compliance(is_elderly):
    hardship_flag = np.random.random() < 0.93 if is_elderly else np.random.random() < 0.90
    hipaa_compliant = np.random.random() < 0.95
    return hardship_flag, hipaa_compliant

# Generate data with structured patterns
data = []
daily_records = n_records / days
for day in range(days):
    current_date = start_date + timedelta(days=day)
    month = current_date.month
    factor = seasonal_factors[month]
    daily_count = int(daily_records * factor + np.random.uniform(-2, 2))  # ±2 for variability
    daily_count = min(daily_count, n_records - len(data))  # Ensure total doesn't exceed n_records
    
    for _ in range(daily_count):
        is_elderly = np.random.random() < elderly_ratio
        call_type = np.random.choice(call_types, p=elderly_weights if is_elderly else base_weights)
        mileage = generate_mileage(month)
        billed_amount = generate_billed_amount(call_type, mileage)
        insurance_payment, patient_payment_due, collected_amount, collection_status = generate_payments(billed_amount, is_elderly, month)
        hardship_flag, hipaa_compliant = generate_hardship_and_compliance(is_elderly)
        data.append([current_date.strftime('%m/%d/%Y'), f'PAT_{len(data)}'.zfill(6), call_type, mileage, billed_amount,
                     insurance_payment, patient_payment_due, collected_amount, collection_status, hardship_flag, hipaa_compliant])

# Pad with remaining records if needed
while len(data) < n_records:
    current_date = start_date + timedelta(days=np.random.randint(0, days))
    month = current_date.month
    is_elderly = np.random.random() < elderly_ratio
    call_type = np.random.choice(call_types, p=elderly_weights if is_elderly else base_weights)
    mileage = generate_mileage(month)
    billed_amount = generate_billed_amount(call_type, mileage)
    insurance_payment, patient_payment_due, collected_amount, collection_status = generate_payments(billed_amount, is_elderly, month)
    hardship_flag, hipaa_compliant = generate_hardship_and_compliance(is_elderly)
    data.append([current_date.strftime('%m/%d/%Y'), f'PAT_{len(data)}'.zfill(6), call_type, mileage, billed_amount,
                 insurance_payment, patient_payment_due, collected_amount, collection_status, hardship_flag, hipaa_compliant])

# Create DataFrame and validate
df = pd.DataFrame(data, columns=['service_date', 'patient_id', 'call_type', 'mileage', 'billed_amount',
                                 'insurance_payment', 'patient_payment_due', 'collected_amount',
                                 'collection_status', 'hardship_flag', 'hipaa_compliant'])
print(f"Generated distribution: {df['collection_status'].value_counts() / n_records}")

# Save to CSV
df.to_csv('ambulance_billing_data.csv', index=False)
print(f"Generated {len(df)} records and saved to 'ambulance_billing_data.csv'")