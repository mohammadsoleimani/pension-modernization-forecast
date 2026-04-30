"""
01_migration_standardisation.py
Reads three legacy files, standardises, and saves clean Parquet.
This script automatically finds the project root, so you can run it from anywhere.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================
# STEP 1: Find the project root directory
# ============================================
def find_project_root():
    """
    Finds the project root by looking for a marker file (scripts/generate_legacy_data.py)
    or the data/legacy folder.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Check if current directory is the project root (has 'scripts' and 'data' folders)
    if os.path.exists(os.path.join(current_dir, 'scripts')) and os.path.exists(os.path.join(current_dir, 'data')):
        return current_dir

    # Check parent directory
    parent_dir = os.path.dirname(current_dir)
    if os.path.exists(os.path.join(parent_dir, 'scripts')) and os.path.exists(os.path.join(parent_dir, 'data')):
        return parent_dir

    # Check grandparent directory (if script is deep in folders)
    grandparent_dir = os.path.dirname(parent_dir)
    if os.path.exists(os.path.join(grandparent_dir, 'scripts')) and os.path.exists(
            os.path.join(grandparent_dir, 'data')):
        return grandparent_dir

    # If not found, use the current directory and hope for the best
    print("Warning: Could not find project root. Using current directory.")
    return current_dir


# Change to project root
PROJECT_ROOT = find_project_root()
os.chdir(PROJECT_ROOT)
print(f"Project root: {PROJECT_ROOT}")
print(f"Current working directory: {os.getcwd()}")

# ============================================
# STEP 2: Create necessary directories
# ============================================
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("reports").mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Starting data migration...")
print("=" * 60)

# ============================================
# STEP 3: Read CSV file (2015-2018)
# ============================================
print("\n1. Reading CSV file...")
csv_path = "data/legacy/contributions_2015_2018.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV file not found at: {os.path.abspath(csv_path)}\n"
                            f"Did you run 'python scripts/generate_legacy_data.py' first?")

df_csv = pd.read_csv(csv_path)
print(f"   CSV columns: {df_csv.columns.tolist()}")
print(f"   Shape: {df_csv.shape}")

# Standardize column names
column_mapping = {
    'EMP_ID': 'employer_id',
    'PP_DATE': 'pay_period',
    'EE_AMT': 'member_contrib',
    'ER_AMT': 'employer_contrib'
}
df_csv.rename(columns=column_mapping, inplace=True)
df_csv['source_file'] = 'csv_2015_2018'
print(f"   After rename: {df_csv.columns.tolist()}")

# ============================================
# STEP 4: Read TXT file (2019-2022)
# ============================================
print("\n2. Reading TXT file...")
txt_path = "data/legacy/contributions_2019_2022.txt"
if not os.path.exists(txt_path):
    raise FileNotFoundError(f"TXT file not found at: {os.path.abspath(txt_path)}")

df_txt = pd.read_csv(txt_path, sep='|')
print(f"   TXT columns: {df_txt.columns.tolist()}")
print(f"   Shape: {df_txt.shape}")

# Standardize column names
txt_mapping = {
    'EmployerCode': 'employer_id',
    'Period': 'pay_period',
    'MemberContribution': 'member_contrib',
    'EmployerContribution': 'employer_contrib'
}
df_txt.rename(columns=txt_mapping, inplace=True)
df_txt['source_file'] = 'txt_2019_2022'
print(f"   After rename: {df_txt.columns.tolist()}")

# ============================================
# STEP 5: Read Excel file (2023-2025)
# ============================================
print("\n3. Reading Excel file...")
excel_path = "data/legacy/2023_2025_contributions.xlsx"
if not os.path.exists(excel_path):
    raise FileNotFoundError(f"Excel file not found at: {os.path.abspath(excel_path)}")

# Read the Excel file - skip the merged header rows
df_excel = pd.read_excel(excel_path,
                         sheet_name="Data",
                         header=None,
                         skiprows=2,
                         names=['employer_id', 'pay_period', 'member_contrib', 'employer_contrib'])
df_excel['source_file'] = 'excel_2023_2025'
print(f"   Excel columns: {df_excel.columns.tolist()}")
print(f"   Shape: {df_excel.shape}")
print(f"   First 2 rows:\n{df_excel.head(2)}")

# ============================================
# STEP 6: Concatenate all data sources
# ============================================
print("\n4. Concatenating all data sources...")
df_all = pd.concat([df_csv, df_txt, df_excel], ignore_index=True, sort=False)
print(f"   Total records after concat: {len(df_all)}")
print(f"   Columns in combined data: {df_all.columns.tolist()}")

# ============================================
# STEP 7: Ensure required columns exist
# ============================================
required_columns = ['employer_id', 'pay_period', 'member_contrib', 'employer_contrib']
missing_columns = [col for col in required_columns if col not in df_all.columns]
if missing_columns:
    print(f"\n   ERROR: Missing columns: {missing_columns}")
    print(f"   Available columns: {df_all.columns.tolist()}")
    raise KeyError(f"Missing required columns: {missing_columns}")

# ============================================
# STEP 8: Parse dates
# ============================================
print("\n5. Parsing dates...")


def parse_pay_period(pp):
    """Parse various date formats to datetime."""
    if pd.isna(pp):
        return pd.NaT

    pp_str = str(pp).strip()

    # Try different formats
    formats = ['%Y-%m', '%Y-%m-%d', '%Y/%m', '%Y/%m/%d', '%Y%m', '%Y-%m-%d %H:%M:%S']
    for fmt in formats:
        try:
            return pd.to_datetime(pp_str, format=fmt)
        except:
            continue

    # Try pandas auto-parsing as last resort
    try:
        return pd.to_datetime(pp_str)
    except:
        return pd.NaT


df_all['pay_period_date'] = df_all['pay_period'].apply(parse_pay_period)

# Check for failed parses
failed_parses = df_all['pay_period_date'].isna().sum()
if failed_parses > 0:
    print(f"   Warning: {failed_parses} records had unparseable dates and will be dropped")
    print(f"   Sample of unparseable values: {df_all[df_all['pay_period_date'].isna()]['pay_period'].head(3).tolist()}")

df_all = df_all.dropna(subset=['pay_period_date'])
print(f"   After date parsing: {len(df_all)} records")

# ============================================
# STEP 9: Convert numeric columns
# ============================================
print("\n6. Converting numeric columns...")

for col in ['member_contrib', 'employer_contrib']:
    df_all[col] = pd.to_numeric(df_all[col], errors='coerce')
    null_count = df_all[col].isna().sum()
    if null_count > 0:
        print(f"   Warning: {null_count} null values in {col} after conversion")

# ============================================
# STEP 10: Impute missing values
# ============================================
print("\n7. Imputing missing values...")

# Rule 1: If member_contrib missing but employer_contrib present, assume member = employer
mask_missing_member = df_all['member_contrib'].isna() & df_all['employer_contrib'].notna()
df_all.loc[mask_missing_member, 'member_contrib'] = df_all.loc[mask_missing_member, 'employer_contrib']
print(f"   Imputed {mask_missing_member.sum()} missing member_contrib values")

# Rule 2: If employer_contrib missing but member_contrib present, assume employer = member
mask_missing_employer = df_all['employer_contrib'].isna() & df_all['member_contrib'].notna()
df_all.loc[mask_missing_employer, 'employer_contrib'] = df_all.loc[mask_missing_employer, 'member_contrib']
print(f"   Imputed {mask_missing_employer.sum()} missing employer_contrib values")

# Drop rows where both are still missing
rows_before = len(df_all)
df_all = df_all.dropna(subset=['member_contrib', 'employer_contrib'])
rows_dropped = rows_before - len(df_all)
if rows_dropped > 0:
    print(f"   Dropped {rows_dropped} rows where both contributions were missing")

# Ensure positive values
df_all = df_all[(df_all['member_contrib'] > 0) & (df_all['employer_contrib'] > 0)]
print(f"   After all cleaning: {len(df_all)} records")

# ============================================
# STEP 11: Add derived columns
# ============================================
print("\n8. Adding derived columns...")
df_all['year'] = df_all['pay_period_date'].dt.year
df_all['month'] = df_all['pay_period_date'].dt.month
df_all['total_contrib'] = df_all['member_contrib'] + df_all['employer_contrib']
print(f"   Added columns: year, month, total_contrib")

# ============================================
# STEP 12: Sort and save
# ============================================
print("\n9. Sorting and saving...")
df_all = df_all.sort_values(['employer_id', 'pay_period_date'])

# Select final columns
final_columns = ['employer_id', 'pay_period_date', 'year', 'month',
                 'member_contrib', 'employer_contrib', 'total_contrib', 'source_file']
df_final = df_all[final_columns]

# Save as Parquet
output_path = "data/processed/unified_contributions.parquet"
df_final.to_parquet(output_path, index=False)

# ============================================
# STEP 13: Summary statistics
# ============================================
print("\n" + "=" * 60)
print("✅ MIGRATION COMPLETE!")
print("=" * 60)
print(f"   Output file: {os.path.abspath(output_path)}")
print(f"   Total records: {len(df_final):,}")
print(f"   Date range: {df_final['pay_period_date'].min()} to {df_final['pay_period_date'].max()}")
print(f"   Total contributions sum: ${df_final['total_contrib'].sum():,.2f}")
print(f"   Unique employers: {df_final['employer_id'].nunique()}")
print(f"   Years covered: {sorted(df_final['year'].unique())}")
print("=" * 60)