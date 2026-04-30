"""
02_trend_analysis.py
Analyzes contribution trends, identifies declining employers, and creates visualizations.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# ============================================
# STEP 1: Find the project root directory
# ============================================
def find_project_root():
    """
    Finds the project root by looking for a marker file (scripts/generate_legacy_data.py)
    or the data/legacy folder.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Check if current directory is the project root
    if os.path.exists(os.path.join(current_dir, 'scripts')) and os.path.exists(os.path.join(current_dir, 'data')):
        return current_dir

    # Check parent directory
    parent_dir = os.path.dirname(current_dir)
    if os.path.exists(os.path.join(parent_dir, 'scripts')) and os.path.exists(os.path.join(parent_dir, 'data')):
        return parent_dir

    # Check grandparent directory
    grandparent_dir = os.path.dirname(parent_dir)
    if os.path.exists(os.path.join(grandparent_dir, 'scripts')) and os.path.exists(
            os.path.join(grandparent_dir, 'data')):
        return grandparent_dir

    # If not found, use current directory
    print("Warning: Could not find project root. Using current directory.")
    return current_dir


# Change to project root
PROJECT_ROOT = find_project_root()
os.chdir(PROJECT_ROOT)
print(f"Project root: {PROJECT_ROOT}")
print(f"Current working directory: {os.getcwd()}")

# ============================================
# STEP 2: Create reports directory
# ============================================
Path("reports").mkdir(parents=True, exist_ok=True)

# ============================================
# STEP 3: Load the cleaned data (supports CSV or Parquet)
# ============================================
print("\n" + "=" * 60)
print("LOADING DATA")
print("=" * 60)

# Try to load Parquet first, then CSV
parquet_path = "data/processed/unified_contributions.parquet"
csv_path = "data/processed/unified_contributions.csv"

if os.path.exists(parquet_path):
    print(f"Loading Parquet file: {parquet_path}")
    df = pd.read_parquet(parquet_path)
elif os.path.exists(csv_path):
    print(f"Loading CSV file: {csv_path}")
    df = pd.read_csv(csv_path)
    # Convert date column back to datetime if needed
    df['pay_period_date'] = pd.to_datetime(df['pay_period_date'])
else:
    raise FileNotFoundError(f"No cleaned data found. Run 01_migration_standardisation.py first.")

print(f"Data loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Date range: {df['pay_period_date'].min()} to {df['pay_period_date'].max()}")
print(f"Unique employers: {df['employer_id'].nunique()}")
print(f"Total contributions: ${df['total_contrib'].sum():,.2f}")

# ============================================
# STEP 4: Load employer metadata
# ============================================
print("\n" + "=" * 60)
print("LOADING EMPLOYER METADATA")
print("=" * 60)

meta_path = "data/legacy/employer_metadata.csv"
if os.path.exists(meta_path):
    employer_meta = pd.read_csv(meta_path)
    print(f"Loaded metadata for {len(employer_meta)} employers")
    # Merge with main dataframe
    df = df.merge(employer_meta[['employer_id', 'size', 'declining_trend']],
                  on='employer_id', how='left')
    print(f"Merged metadata into main dataframe")
else:
    print("Warning: employer_metadata.csv not found. Creating default values.")
    # Create default metadata
    employer_ids = df['employer_id'].unique()
    employer_meta = pd.DataFrame({
        'employer_id': employer_ids,
        'size': ['medium'] * len(employer_ids),
        'declining_trend': [False] * len(employer_ids)
    })
    df = df.merge(employer_meta, on='employer_id', how='left')

# ============================================
# STEP 5: Aggregate to monthly totals
# ============================================
print("\n" + "=" * 60)
print("AGGREGATING MONTHLY TOTALS")
print("=" * 60)

monthly_total = df.groupby('pay_period_date')['total_contrib'].sum().reset_index()
monthly_total.set_index('pay_period_date', inplace=True)
print(f"Monthly data shape: {monthly_total.shape}")
print(f"First 3 months:\n{monthly_total.head(3)}")
print(f"Last 3 months:\n{monthly_total.tail(3)}")

# ============================================
# STEP 6: Plot 1 - Overall trend
# ============================================
print("\n" + "=" * 60)
print("CREATING VISUALIZATIONS")
print("=" * 60)

plt.figure(figsize=(12, 5))
plt.plot(monthly_total.index, monthly_total['total_contrib'],
         color='#2c3e50', linewidth=2, marker='o', markersize=3)
plt.title('Total Pension Contributions (All Employers) - Monthly', fontsize=14, fontweight='bold')
plt.ylabel('Total Contributions ($)', fontsize=12)
plt.xlabel('Date', fontsize=12)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('reports/overall_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: reports/overall_trend.png")

# ============================================
# STEP 7: Seasonal decomposition (requires at least 2 years of data)
# ============================================
if len(monthly_total) >= 24:
    print("\nPerforming seasonal decomposition...")
    try:
        decomposition = seasonal_decompose(monthly_total['total_contrib'],
                                           model='additive',
                                           period=12)

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

        decomposition.observed.plot(ax=axes[0], color='black')
        axes[0].set_title('Observed', fontweight='bold')
        axes[0].set_ylabel('$')

        decomposition.trend.plot(ax=axes[1], color='red')
        axes[1].set_title('Trend', fontweight='bold')
        axes[1].set_ylabel('$')

        decomposition.seasonal.plot(ax=axes[2], color='green')
        axes[2].set_title('Seasonal', fontweight='bold')
        axes[2].set_ylabel('$')

        decomposition.resid.plot(ax=axes[3], color='gray')
        axes[3].set_title('Residual', fontweight='bold')
        axes[3].set_ylabel('$')

        plt.tight_layout()
        plt.savefig('reports/decomposition.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("   Saved: reports/decomposition.png")
    except Exception as e:
        print(f"   Warning: Could not perform decomposition: {e}")
else:
    print(f"\n   Skipping decomposition (need 24+ months, have {len(monthly_total)})")

# ============================================
# STEP 8: Employer-level trend analysis
# ============================================
print("\n" + "=" * 60)
print("EMPLOYER-LEVEL TREND ANALYSIS")
print("=" * 60)

results = []

for emp_id in df['employer_id'].unique():
    # Get data for this employer
    emp_data = df[df['employer_id'] == emp_id].groupby('pay_period_date')['total_contrib'].sum().reset_index()

    # Need at least 24 months for meaningful trend
    if len(emp_data) < 12:  # Reduced to 12 months for more employers
        continue

    # Create time index (months since first date)
    emp_data['time_index'] = (emp_data['pay_period_date'] - emp_data['pay_period_date'].min()).dt.days / 30.44

    # Perform linear regression
    try:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            emp_data['time_index'],
            emp_data['total_contrib']
        )

        # Calculate annual percent change
        mean_contrib = emp_data['total_contrib'].mean()
        if mean_contrib > 0:
            annual_change_pct = (slope * 12) / mean_contrib * 100
        else:
            annual_change_pct = 0

        results.append({
            'employer_id': emp_id,
            'slope': slope,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'significant_decline': slope < 0 and p_value < 0.05,
            'annual_change_pct': annual_change_pct,
            'months_of_data': len(emp_data),
            'avg_monthly_contrib': mean_contrib
        })
    except Exception as e:
        print(f"   Error processing employer {emp_id}: {e}")
        continue

trend_df = pd.DataFrame(results)
print(f"\nAnalyzed {len(trend_df)} employers (with sufficient data)")

# Identify declining employers
declining_employers = trend_df[trend_df['significant_decline'] == True]
print(f"\n📉 Employers with statistically significant declining trend: {len(declining_employers)}")
if len(declining_employers) > 0:
    print("\nDeclining employers details:")
    print(declining_employers[['employer_id', 'annual_change_pct', 'p_value']].to_string(index=False))
else:
    print("   No employers with significant decline detected")

# Growing employers
growing_employers = trend_df[(trend_df['slope'] > 0) & (trend_df['significant'] == True)]
print(f"\n📈 Employers with statistically significant growing trend: {len(growing_employers)}")

# Save trend results
trend_df.to_csv('data/processed/employer_trends.csv', index=False)
print(f"\n   Saved: data/processed/employer_trends.csv")

# ============================================
# STEP 9: Plot declining employers
# ============================================
if len(declining_employers) > 0:
    plt.figure(figsize=(12, 6))

    for emp_id in declining_employers['employer_id'].values[:10]:  # Limit to top 10
        emp_ts = df[df['employer_id'] == emp_id].groupby('pay_period_date')['total_contrib'].sum()
        plt.plot(emp_ts.index, emp_ts.values,
                 label=f"Employer {emp_id}", linewidth=2, marker='o', markersize=3)

    plt.title('Declining Employers: Contribution Trends', fontsize=14, fontweight='bold')
    plt.ylabel('Monthly Contributions ($)', fontsize=12)
    plt.xlabel('Date', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('reports/declining_employers.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   Saved: reports/declining_employers.png")
else:
    print("\n   No declining employers to plot")

# ============================================
# STEP 10: Summary statistics by employer size
# ============================================
print("\n" + "=" * 60)
print("SUMMARY STATISTICS BY EMPLOYER SIZE")
print("=" * 60)

if 'size' in df.columns:
    size_summary = df.groupby('size').agg({
        'employer_id': 'nunique',
        'total_contrib': ['sum', 'mean', 'std']
    }).round(2)
    print(size_summary)

    # Plot by size
    plt.figure(figsize=(10, 6))
    size_totals = df.groupby('size')['total_contrib'].sum().sort_values()
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    size_totals.plot(kind='bar', color=colors)
    plt.title('Total Contributions by Employer Size', fontsize=14, fontweight='bold')
    plt.ylabel('Total Contributions ($)', fontsize=12)
    plt.xlabel('Employer Size', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('reports/contributions_by_size.png', dpi=150)
    plt.close()
    print("\n   Saved: reports/contributions_by_size.png")

# ============================================
# STEP 11: Final summary
# ============================================
print("\n" + "=" * 60)
print("✅ TREND ANALYSIS COMPLETE!")
print("=" * 60)
print(f"\nSummary:")
print(f"   • Total analyzed employers: {len(trend_df)}")
print(f"   • Declining (p<0.05): {len(declining_employers)}")
print(f"   • Growing (p<0.05): {len(growing_employers)}")
print(f"   • No significant trend: {len(trend_df) - len(declining_employers) - len(growing_employers)}")
print(f"\nOutput files generated:")
print(f"   • reports/overall_trend.png")
if len(monthly_total) >= 24:
    print(f"   • reports/decomposition.png")
if len(declining_employers) > 0:
    print(f"   • reports/declining_employers.png")
print(f"   • reports/contributions_by_size.png")
print(f"   • data/processed/employer_trends.csv")
print("=" * 60)