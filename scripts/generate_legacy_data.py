"""
generate_legacy_data.py
Creates synthetic pension contribution data (2015-2025) in multiple messy formats.
Run this script once before using the notebooks.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import random

# ------------------------------
# Configuration
# ------------------------------
OUTPUT_DIR = "data/legacy"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)
random.seed(42)

# Employer details (20 employers, different sizes and join years)
employers = []
for i in range(1, 21):
    join_year = random.choice([2015, 2016, 2017, 2018, 2019, 2020])
    size = random.choice(["small", "medium", "large"])
    employers.append({
        "employer_id": i,
        "name": f"Employer_{i}",
        "join_year": join_year,
        "size": size,
        "declining_trend": True if i in [3, 7, 12] else False  # 3 employers with decline
    })
employer_df = pd.DataFrame(employers)
employer_df.to_csv(os.path.join(OUTPUT_DIR, "employer_metadata.csv"), index=False)


# Helper: monthly contribution for one employer in one month
def monthly_contrib(employer, year, month):
    """Return (member_contrib, employer_contrib) for given employer and month."""
    base_gross = 50000  # average annual salary
    if employer["size"] == "small":
        employee_count = 50
    elif employer["size"] == "medium":
        employee_count = 200
    else:
        employee_count = 800

    # Seasonal effect: lower in Dec/Jan (vacations)
    seasonal = 0.9 if month in [12, 1] else 1.0

    # Long-term trend: +2% per year, but some employers have declining trend
    year_index = year - 2015
    if employer["declining_trend"]:
        growth = 1.0 - 0.03 * year_index  # -3% per year
    else:
        growth = 1.0 + 0.02 * year_index  # +2% per year

    # COVID shock 2020-2021
    if year in [2020, 2021]:
        covid = 0.85
    else:
        covid = 1.0

    # Random noise
    noise = np.random.normal(1.0, 0.05)

    total_gross = base_gross * employee_count * seasonal * growth * covid * noise
    total_gross = max(total_gross, 1000)  # floor

    member_rate = 0.095  # 9.5%
    employer_rate = 0.095
    member_contrib = total_gross * member_rate
    employer_contrib = total_gross * employer_rate

    return round(member_contrib, 2), round(employer_contrib, 2)


# ------------------------------
# Generate data for all years/months
# ------------------------------
all_records = []  # will collect for all formats

for emp in employers:
    start_year = emp["join_year"]
    for year in range(start_year, 2026):
        for month in range(1, 13):
            # Skip months before join year (e.g., join in July 2018 -> skip Jan-Jun 2018)
            if year == start_year and month < random.choice([1, 2, 3, 4, 5, 6, 7]):
                continue
            memb, empl = monthly_contrib(emp, year, month)
            # Randomly introduce missing or zero contributions (messy)
            if random.random() < 0.02:  # 2% chance of missing member contribution
                memb = None
            if random.random() < 0.01:  # 1% chance zero employer contrib
                empl = 0
            all_records.append({
                "employer_id": emp["employer_id"],
                "year": year,
                "month": month,
                "pay_period": f"{year}-{month:02d}",
                "member_contrib": memb,
                "employer_contrib": empl
            })

df_full = pd.DataFrame(all_records)

# ------------------------------
# Split into three legacy formats
# ------------------------------
# Format 1: CSV (2015-2018) with old column names
df_csv = df_full[(df_full['year'] >= 2015) & (df_full['year'] <= 2018)].copy()
df_csv = df_csv.rename(columns={
    'employer_id': 'EMP_ID',
    'pay_period': 'PP_DATE',
    'member_contrib': 'EE_AMT',
    'employer_contrib': 'ER_AMT'
})[['EMP_ID', 'PP_DATE', 'EE_AMT', 'ER_AMT']]
df_csv.to_csv(os.path.join(OUTPUT_DIR, "contributions_2015_2018.csv"), index=False)

# Format 2: Pipe-delimited .txt (2019-2022) with different column order
df_txt = df_full[(df_full['year'] >= 2019) & (df_full['year'] <= 2022)].copy()
df_txt = df_txt.rename(columns={
    'employer_id': 'EmployerCode',
    'pay_period': 'Period',
    'member_contrib': 'MemberContribution',
    'employer_contrib': 'EmployerContribution'
})[['EmployerCode', 'Period', 'MemberContribution', 'EmployerContribution']]
txt_path = os.path.join(OUTPUT_DIR, "contributions_2019_2022.txt")
df_txt.to_csv(txt_path, sep='|', index=False)

# Format 3: Messy Excel (2023-2025) with merged header cells
df_excel = df_full[(df_full['year'] >= 2023) & (df_full['year'] <= 2025)].copy()
df_excel = df_excel[['employer_id', 'pay_period', 'member_contrib', 'employer_contrib']]
# Simulate merged header: write to Excel with a top row "Pension Contributions 2023-2025"
excel_path = os.path.join(OUTPUT_DIR, "2023_2025_contributions.xlsx")
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    # Create a dummy merged header
    dummy_header = pd.DataFrame([[""]] * 4, columns=["A"])
    dummy_header.to_excel(writer, sheet_name="Data", header=False, index=False, startrow=0)
    # Write actual data starting row 2
    df_excel.to_excel(writer, sheet_name="Data", index=False, startrow=2)
    # Merge cells for header (optional, but messy)
    worksheet = writer.sheets["Data"]
    worksheet.merge_cells('A1:D1')
    worksheet['A1'] = "Pension Contributions 2023-2025 (unofficial)"
print(f"Generated legacy data in {OUTPUT_DIR}")