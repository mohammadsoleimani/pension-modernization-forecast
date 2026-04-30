"""
03_forecasting_actuarial.py
Forecasts total contributions for next 12 months using Holt-Winters method.
Generates actuarial summary and sensitivity analysis.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error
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
# STEP 3: Load the cleaned data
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
    df['pay_period_date'] = pd.to_datetime(df['pay_period_date'])
else:
    raise FileNotFoundError(f"No cleaned data found. Run 01_migration_standardisation.py first.")

print(f"Data loaded successfully!")
print(f"Shape: {df.shape}")
print(f"Date range: {df['pay_period_date'].min()} to {df['pay_period_date'].max()}")

# ============================================
# STEP 4: Prepare time series data
# ============================================
print("\n" + "=" * 60)
print("PREPARING TIME SERIES DATA")
print("=" * 60)

# Aggregate to monthly totals
monthly = df.groupby('pay_period_date')['total_contrib'].sum().reset_index()
monthly.columns = ['ds', 'y']
monthly.set_index('ds', inplace=True)

# Ensure we have complete monthly data
monthly = monthly.asfreq('MS')  # MS = Month Start
print(f"Monthly data shape: {monthly.shape}")
print(f"Date range: {monthly.index.min()} to {monthly.index.max()}")
print(f"Total months: {len(monthly)}")
print(f"\nFirst 6 months:\n{monthly.head(6)}")
print(f"\nLast 6 months:\n{monthly.tail(6)}")

# ============================================
# STEP 5: Split into training and test sets
# ============================================
print("\n" + "=" * 60)
print("TRAIN/TEST SPLIT")
print("=" * 60)

test_months = 12
train = monthly.iloc[:-test_months]
test = monthly.iloc[-test_months:]

print(f"Training data: {train.index.min()} to {train.index.max()} ({len(train)} months)")
print(f"Test data: {test.index.min()} to {test.index.max()} ({len(test)} months)")
print(f"Total contributions in test period: ${test['y'].sum():,.2f}")

# ============================================
# STEP 6: Fit Holt-Winters model
# ============================================
print("\n" + "=" * 60)
print("FITTING HOLT-WINTERS MODEL")
print("=" * 60)

try:
    # Try additive seasonality first
    model = ExponentialSmoothing(
        train['y'],
        seasonal_periods=12,
        trend='add',
        seasonal='add',
        initialization_method='estimated'
    )
    fitted_model = model.fit()
    print("Model: Additive trend + Additive seasonality")
except:
    # Fallback to multiplicative if additive fails
    model = ExponentialSmoothing(
        train['y'],
        seasonal_periods=12,
        trend='add',
        seasonal='mul',
        initialization_method='estimated'
    )
    fitted_model = model.fit()
    print("Model: Additive trend + Multiplicative seasonality")

print(f"Model fitted successfully!")
print(f"Smoothing parameters:")
print(f"  - Level (alpha): {fitted_model.params['smoothing_level']:.3f}")
print(f"  - Trend (beta): {fitted_model.params['smoothing_trend']:.3f}")
print(f"  - Seasonal (gamma): {fitted_model.params['smoothing_seasonal']:.3f}")

# ============================================
# STEP 7: Generate forecasts
# ============================================
print("\n" + "=" * 60)
print("GENERATING FORECASTS")
print("=" * 60)

# Forecast for test period + next 12 months
forecast_train = fitted_model.predict(start=train.index[0], end=train.index[-1])
forecast_test = fitted_model.predict(start=test.index[0], end=test.index[-1])
forecast_future = fitted_model.forecast(steps=test_months * 2)  # 24 months total

# Calculate confidence intervals (approximate using historical error)
residuals = train['y'] - forecast_train
residual_std = residuals.std()
forecast_future_lower = forecast_future - (1.28 * residual_std)  # 80% CI
forecast_future_upper = forecast_future + (1.28 * residual_std)  # 80% CI

# ============================================
# STEP 8: Evaluate model performance
# ============================================
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Calculate metrics on test set
mape = mean_absolute_percentage_error(test['y'], forecast_test) * 100
mae = mean_absolute_error(test['y'], forecast_test)
rmse = np.sqrt(((test['y'] - forecast_test) ** 2).mean())

print(f"Test Set Performance (last {test_months} months):")
print(f"  - MAPE: {mape:.2f}%")
print(f"  - MAE: ${mae:,.2f}")
print(f"  - RMSE: ${rmse:,.2f}")

# ============================================
# STEP 9: Plot 1 - Historical vs Forecast with confidence intervals
# ============================================
print("\n" + "=" * 60)
print("CREATING VISUALIZATIONS")
print("=" * 60)

plt.figure(figsize=(14, 7))

# Plot historical data
plt.plot(train.index, train['y'], label='Historical (Training)', color='blue', linewidth=2)
plt.plot(test.index, test['y'], label='Historical (Test)', color='green', linewidth=2)

# Plot forecasts
plt.plot(forecast_future.index, forecast_future,
         label='Forecast (Next 24 Months)', color='red', linewidth=2, linestyle='--')

# Add confidence interval
plt.fill_between(forecast_future.index,
                 forecast_future_lower,
                 forecast_future_upper,
                 color='red', alpha=0.2, label='80% Confidence Interval')

# Add vertical line for forecast start
plt.axvline(x=test.index[0], color='gray', linestyle=':', alpha=0.7)
plt.text(test.index[0], plt.ylim()[1] * 0.9, 'Forecast Start',
         rotation=90, ha='right', va='top')

plt.title('Pension Contributions Forecast - Next 24 Months', fontsize=16, fontweight='bold')
plt.ylabel('Total Contributions ($)', fontsize=12)
plt.xlabel('Date', fontsize=12)
plt.legend(loc='best')
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('reports/forecast_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: reports/forecast_plot.png")

# ============================================
# STEP 10: Plot 2 - Forecast vs Actual (Zoomed)
# ============================================
plt.figure(figsize=(12, 6))

# Last 24 months of historical + forecast
last_24_historical = monthly.iloc[-24:]

plt.plot(last_24_historical.index, last_24_historical['y'],
         label='Actual', color='blue', linewidth=2, marker='o', markersize=4)
plt.plot(forecast_future.index[:test_months * 2], forecast_future[:test_months * 2],
         label='Forecast', color='red', linewidth=2, linestyle='--', marker='s', markersize=4)

plt.title('12-Month Forecast vs Actual (Last 24 Months)', fontsize=14, fontweight='bold')
plt.ylabel('Total Contributions ($)', fontsize=12)
plt.xlabel('Date', fontsize=12)
plt.legend()
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('reports/forecast_zoom.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: reports/forecast_zoom.png")

# ============================================
# STEP 11: Plot 3 - Seasonal Pattern
# ============================================
plt.figure(figsize=(12, 5))

# Extract seasonal components
if hasattr(fitted_model, 'seasonal'):
    seasonal = fitted_model.seasonal
    plt.plot(seasonal.index, seasonal.values, color='purple', linewidth=2, marker='o')
    plt.title('Seasonal Pattern in Pension Contributions', fontsize=14, fontweight='bold')
    plt.ylabel('Seasonal Effect ($)', fontsize=12)
    plt.xlabel('Month', fontsize=12)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('reports/seasonal_pattern.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   Saved: reports/seasonal_pattern.png")

# ============================================
# STEP 12: Save forecast data
# ============================================
print("\n" + "=" * 60)
print("SAVING FORECAST DATA")
print("=" * 60)

# Create forecast dataframe
forecast_df = pd.DataFrame({
    'ds': forecast_future.index,
    'forecast': forecast_future.values,
    'forecast_lower_80': forecast_future_lower.values,
    'forecast_upper_80': forecast_future_upper.values
})
forecast_df.to_csv('data/processed/forecast_next_24_months.csv', index=False)
print("   Saved: data/processed/forecast_next_24_months.csv")

# Calculate projections
total_next_12_months = forecast_future[:12].sum()
total_next_12_lower = forecast_future_lower[:12].sum()
total_next_12_upper = forecast_future_upper[:12].sum()

total_next_24_months = forecast_future.sum()
total_next_24_lower = forecast_future_lower.sum()
total_next_24_upper = forecast_future_upper.sum()

# ============================================
# STEP 13: Sensitivity analysis (employer decline impact)
# ============================================
print("\n" + "=" * 60)
print("SENSITIVITY ANALYSIS")
print("=" * 60)

# Load trend analysis results
trend_path = "data/processed/employer_trends.csv"
if os.path.exists(trend_path):
    trend_df = pd.read_csv(trend_path)
    declining_employers = trend_df[trend_df['significant_decline'] == True]

    if len(declining_employers) > 0:
        # Get last year's total contributions
        last_year = monthly.iloc[-12:]['y'].sum()

        # Estimate impact of 10% reduction from declining employers
        # We need their contribution share from original data
        declining_ids = declining_employers['employer_id'].tolist()
        declining_contrib = df[df['employer_id'].isin(declining_ids)]['total_contrib'].sum()
        total_contrib = df['total_contrib'].sum()
        declining_share = declining_contrib / total_contrib

        impact_10pct = declining_share * 0.10 * 100
        impact_20pct = declining_share * 0.20 * 100

        print(
            f"\nDeclining employers (IDs: {declining_ids}) account for {declining_share * 100:.1f}% of total contributions")
        print(f"Impact on total contributions if they reduce by:")
        print(f"  - 10% reduction: -{impact_10pct:.2f}% total contributions")
        print(f"  - 20% reduction: -{impact_20pct:.2f}% total contributions")
    else:
        impact_10pct = 0
        impact_20pct = 0
        print("No declining employers found for sensitivity analysis")
else:
    impact_10pct = 0
    impact_20pct = 0
    print("employer_trends.csv not found. Run 02_trend_analysis.py first for sensitivity analysis")

# ============================================
# STEP 14: Generate actuarial summary report
# ============================================
print("\n" + "=" * 60)
print("GENERATING ACTUARIAL SUMMARY")
print("=" * 60)

summary_text = f"""
================================================================================
                    ACTUARIAL FORECAST SUMMARY REPORT
================================================================================
Prepared for: Provident10 Pension Administration
Date: {pd.Timestamp.now().strftime('%Y-%m-%d')}
Method: Holt-Winters Exponential Smoothing (Seasonal Period=12)

================================================================================
MODEL PERFORMANCE
================================================================================
Test Period: {test.index[0].strftime('%Y-%m')} to {test.index[-1].strftime('%Y-%m')}
MAPE (Mean Absolute Percentage Error): {mape:.2f}%
MAE (Mean Absolute Error): ${mae:,.2f}
RMSE (Root Mean Square Error): ${rmse:,.2f}
Residual Standard Deviation: ${residual_std:,.2f}

================================================================================
FORECAST RESULTS (Next 12 Months)
================================================================================
Period: {forecast_future.index[0].strftime('%Y-%m')} to {forecast_future.index[11].strftime('%Y-%m')}

Point Forecast Total: ${total_next_12_months:,.2f}
80% Confidence Interval Lower: ${total_next_12_lower:,.2f}
80% Confidence Interval Upper: ${total_next_12_upper:,.2f}

Monthly Average Forecast: ${total_next_12_months / 12:,.2f}

================================================================================
FORECAST RESULTS (Next 24 Months)
================================================================================
Period: {forecast_future.index[0].strftime('%Y-%m')} to {forecast_future.index[23].strftime('%Y-%m')}

Point Forecast Total: ${total_next_24_months:,.2f}
80% Confidence Interval Lower: ${total_next_24_lower:,.2f}
80% Confidence Interval Upper: ${total_next_24_upper:,.2f}

================================================================================
SENSITIVITY ANALYSIS - Employer Decline Scenarios
================================================================================
Assumption: {len(declining_employers) if 'declining_employers' in dir() else 0} employer(s) with statistically significant declining trend

Scenario 1 - 10% Reduction from Declining Employers:
   Estimated impact: -{impact_10pct:.2f}% of total contributions

Scenario 2 - 20% Reduction from Declining Employers:
   Estimated impact: -{impact_20pct:.2f}% of total contributions

================================================================================
ACTUARIAL RECOMMENDATIONS
================================================================================
1. The forecast suggests {'increasing' if forecast_future[11] > train['y'].iloc[-1] else 'stable/declining'} contribution trend.
2. 80% confidence intervals provide range for stress testing.
3. Monitor the {len(declining_employers) if 'declining_employers' in dir() else 0} employer(s) with negative trends for potential funding impact.
4. Update forecast quarterly as new payroll data becomes available.
5. Consider implementing automated alerts when employer contributions deviate >10% from forecast.

================================================================================
NEXT STEPS
================================================================================
• Integrate this forecast into annual actuarial valuation
• Develop Power BI dashboard for real-time monitoring
• Extend model to incorporate employer-level demographic data
• Schedule quarterly forecast refresh

================================================================================
Report generated by: Pension Modernization & Forecasting Pipeline
================================================================================
"""

# Save summary report
with open('reports/actuarial_forecast_summary.txt', 'w') as f:
    f.write(summary_text)

print("   Saved: reports/actuarial_forecast_summary.txt")

# Also save as PDF-friendly format (markdown)
with open('reports/forecast_summary.md', 'w') as f:
    f.write(summary_text.replace('=' * 80, '---').replace('=', '#'))

print("   Saved: reports/forecast_summary.md")

# ============================================
# STEP 15: Final summary
# ============================================
print("\n" + "=" * 60)
print("✅ FORECASTING COMPLETE!")
print("=" * 60)
print(f"\nKey Results:")
print(f"   • Forecast MAPE: {mape:.2f}% (test period)")
print(f"   • Next 12 months projected: ${total_next_12_months:,.2f}")
print(f"   • 80% confidence interval: ${total_next_12_lower:,.2f} - ${total_next_12_upper:,.2f}")
print(f"\nOutput files generated:")
print(f"   • reports/forecast_plot.png (Main forecast chart)")
print(f"   • reports/forecast_zoom.png (Zoomed view)")
print(f"   • reports/seasonal_pattern.png (Seasonal decomposition)")
print(f"   • reports/actuarial_forecast_summary.txt (Full report)")
print(f"   • data/processed/forecast_next_24_months.csv (Raw forecast data)")
print("=" * 60)

# Print a preview of the forecast
print("\n" + "=" * 60)
print("FORECAST PREVIEW (Next 6 Months)")
print("=" * 60)
preview = forecast_df.head(6).copy()
preview['forecast'] = preview['forecast'].apply(lambda x: f"${x:,.0f}")
preview['forecast_lower_80'] = preview['forecast_lower_80'].apply(lambda x: f"${x:,.0f}")
preview['forecast_upper_80'] = preview['forecast_upper_80'].apply(lambda x: f"${x:,.0f}")
print(preview.to_string(index=False))
print("=" * 60)