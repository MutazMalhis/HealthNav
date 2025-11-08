"""
HealthNav: Data Preprocessing Pipeline (No Functions Version)
Step 1 - loads, cleans, and prepares the Pima dataset
Updated: Uses IQR method for outliers with boxplot visualization
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Set random seed for reproducibility
np.random.seed(42)

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("\n" + "="*60)
print("HEALTHNAV: DATA PREPROCESSING PIPELINE")
print("="*60)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

df = pd.read_csv('diabetes.csv')
print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================================================

print("\n" + "="*60)
print("EXPLORATORY DATA ANALYSIS")
print("="*60)

# Basic statistics
print("\nBasic Statistics:")
print(df.describe())

# Missing values (zeros that shouldn't be zero)
print("\nZero values (potential missing data):")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    zero_count = (df[col] == 0).sum()
    zero_pct = (zero_count / len(df)) * 100
    print(f"  {col}: {zero_count} ({zero_pct:.1f}%)")

# Target distribution
print("\nTarget Distribution (Outcome):")
print(df['Outcome'].value_counts())
print(f"  Class 0 (No Diabetes): {(df['Outcome']==0).sum()} ({(df['Outcome']==0).sum()/len(df)*100:.1f}%)")
print(f"  Class 1 (Diabetes): {(df['Outcome']==1).sum()} ({(df['Outcome']==1).sum()/len(df)*100:.1f}%)")

# ============================================================================
# STEP 3: HANDLE MISSING VALUES
# ============================================================================

print("\n" + "="*60)
print("HANDLING MISSING VALUES")
print("="*60)

df_clean = df.copy()

# Columns where zero indicates missing data
zero_to_nan_cols = ['Glucose', 'BloodPressure', 'BMI']

for col in zero_to_nan_cols:
    # Replace zeros with NaN
    df_clean[col] = df_clean[col].replace(0, np.nan)
    
    # Count missing
    missing_count = df_clean[col].isna().sum()
    print(f"\n{col}:")
    print(f"  Missing values: {missing_count}")
    
    # Impute with median
    median_val = df_clean[col].median()
    df_clean[col].fillna(median_val, inplace=True)
    print(f"  Imputed with median: {median_val:.2f}")

# ============================================================================
# STEP 4: FEATURE SELECTION
# ============================================================================

print("\n" + "="*60)
print("FEATURE SELECTION")
print("="*60)

# Features matching the project specification
feature_cols = ['Age', 'BMI', 'BloodPressure', 'Glucose']
target_col = 'Outcome'

X = df_clean[feature_cols]
y = df_clean[target_col]

print(f"\nSelected features: {feature_cols}")
print(f"Target: {target_col}")
print(f"Feature matrix shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ============================================================================
# STEP 5: VISUALIZE OUTLIERS (BEFORE TREATMENT)
# ============================================================================

print("\n" + "="*60)
print("OUTLIER DETECTION - BOXPLOT VISUALIZATION")
print("="*60)

print("\nGenerating boxplots BEFORE outlier treatment...")

# Create figure with 2 rows and 2 columns for the 4 features
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Boxplots - Before Outlier Treatment', fontsize=16, fontweight='bold', y=0.995)

# Flatten axes array for easier iteration
axes = axes.flatten()

# Plot boxplot for each feature
for idx, col in enumerate(feature_cols):
    ax = axes[idx]
    
    # Create boxplot
    bp = ax.boxplot(X[col], vert=True, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor='lightblue', alpha=0.7),
                    medianprops=dict(color='red', linewidth=2),
                    whiskerprops=dict(color='black', linewidth=1.5),
                    capprops=dict(color='black', linewidth=1.5),
                    flierprops=dict(marker='o', markerfacecolor='red', markersize=6, alpha=0.5))
    
    # Calculate statistics
    q1 = X[col].quantile(0.25)
    q3 = X[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    # Count outliers
    outliers = X[(X[col] < lower_bound) | (X[col] > upper_bound)][col]
    outlier_count = len(outliers)
    outlier_pct = (outlier_count / len(X)) * 100
    
    # Add title and labels
    ax.set_title(f'{col}\n{outlier_count} outliers ({outlier_pct:.1f}%)', 
                fontsize=12, fontweight='bold')
    ax.set_ylabel('Value', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Add statistics text
    stats_text = f'Q1: {q1:.1f}\nQ3: {q3:.1f}\nIQR: {iqr:.1f}\nLower: {lower_bound:.1f}\nUpper: {upper_bound:.1f}'
    ax.text(1.15, 0.5, stats_text, transform=ax.transAxes, 
            fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('boxplot_before_outlier_treatment.png', dpi=150, bbox_inches='tight')
print("✓ Saved: boxplot_before_outlier_treatment.png")
plt.close()

# ============================================================================
# STEP 6: HANDLE OUTLIERS USING IQR METHOD
# ============================================================================

print("\n" + "="*60)
print("HANDLING OUTLIERS - IQR METHOD (Q1, Q3)")
print("="*60)

X_clean = X.copy()

# Store outlier statistics for later
outlier_stats = []

for col in feature_cols:
    print(f"\n{col}:")
    
    # Calculate Q1, Q3, and IQR
    q1 = X_clean[col].quantile(0.25)
    q3 = X_clean[col].quantile(0.75)
    iqr = q3 - q1
    
    print(f"  Q1 (25th percentile): {q1:.2f}")
    print(f"  Q3 (75th percentile): {q3:.2f}")
    print(f"  IQR (Q3 - Q1): {iqr:.2f}")
    
    # Calculate outlier bounds
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    print(f"  Lower bound (Q1 - 1.5*IQR): {lower_bound:.2f}")
    print(f"  Upper bound (Q3 + 1.5*IQR): {upper_bound:.2f}")
    
    # Count outliers before treatment
    outliers_low = (X_clean[col] < lower_bound).sum()
    outliers_high = (X_clean[col] > upper_bound).sum()
    total_outliers = outliers_low + outliers_high
    
    print(f"  Outliers below lower bound: {outliers_low}")
    print(f"  Outliers above upper bound: {outliers_high}")
    print(f"  Total outliers: {total_outliers} ({total_outliers/len(X_clean)*100:.1f}%)")
    
    # Cap outliers at the bounds
    X_clean[col] = X_clean[col].clip(lower=lower_bound, upper=upper_bound)
    
    print(f"   Outliers capped to [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    # Store stats for comparison
    outlier_stats.append({
        'feature': col,
        'q1': q1,
        'q3': q3,
        'iqr': iqr,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outliers_count': total_outliers,
        'outliers_pct': total_outliers/len(X_clean)*100
    })

# ============================================================================
# STEP 7: VISUALIZE OUTLIERS (AFTER TREATMENT)
# ============================================================================

print("\n" + "="*60)
print("GENERATING BOXPLOTS AFTER OUTLIER TREATMENT")
print("="*60)

# Create figure with 2 rows and 2 columns
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Boxplots - After Outlier Treatment (IQR Method)', fontsize=16, fontweight='bold', y=0.995)

# Flatten axes array
axes = axes.flatten()

# Plot boxplot for each feature
for idx, col in enumerate(feature_cols):
    ax = axes[idx]
    
    # Create boxplot
    bp = ax.boxplot(X_clean[col], vert=True, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor='lightgreen', alpha=0.7),
                    medianprops=dict(color='darkgreen', linewidth=2),
                    whiskerprops=dict(color='black', linewidth=1.5),
                    capprops=dict(color='black', linewidth=1.5),
                    flierprops=dict(marker='o', markerfacecolor='orange', markersize=6, alpha=0.5))
    
    # Get statistics after treatment
    q1_after = X_clean[col].quantile(0.25)
    q3_after = X_clean[col].quantile(0.75)
    iqr_after = q3_after - q1_after
    
    # Count remaining outliers (should be very few or none)
    lower_bound = q1_after - 1.5 * iqr_after
    upper_bound = q3_after + 1.5 * iqr_after
    outliers_remaining = X_clean[(X_clean[col] < lower_bound) | (X_clean[col] > upper_bound)][col]
    
    # Add title
    ax.set_title(f'{col}\n{len(outliers_remaining)} outliers remaining', 
                fontsize=12, fontweight='bold')
    ax.set_ylabel('Value', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Add statistics text
    stats_text = f'Q1: {q1_after:.1f}\nQ3: {q3_after:.1f}\nIQR: {iqr_after:.1f}\nMin: {X_clean[col].min():.1f}\nMax: {X_clean[col].max():.1f}'
    ax.text(1.15, 0.5, stats_text, transform=ax.transAxes, 
            fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
plt.savefig('boxplot_after_outlier_treatment.png', dpi=150, bbox_inches='tight')
print("✓ Saved: boxplot_after_outlier_treatment.png")
plt.close()

# ============================================================================
# STEP 8: COMPARISON VISUALIZATION
# ============================================================================

print("\n" + "="*60)
print("GENERATING BEFORE/AFTER COMPARISON")
print("="*60)

# Create side-by-side comparison
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
fig.suptitle('Outlier Treatment Comparison: Before vs After', fontsize=16, fontweight='bold')

for idx, col in enumerate(feature_cols):
    # Before (top row)
    ax_before = axes[0, idx]
    ax_before.boxplot(X[col], vert=True, patch_artist=True, widths=0.5,
                     boxprops=dict(facecolor='lightcoral', alpha=0.7),
                     medianprops=dict(color='darkred', linewidth=2))
    ax_before.set_title(f'{col}\nBefore', fontsize=11, fontweight='bold')
    ax_before.set_ylabel('Value', fontsize=9)
    ax_before.grid(axis='y', alpha=0.3)
    
    # After (bottom row)
    ax_after = axes[1, idx]
    ax_after.boxplot(X_clean[col], vert=True, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor='lightgreen', alpha=0.7),
                    medianprops=dict(color='darkgreen', linewidth=2))
    ax_after.set_title(f'{col}\nAfter', fontsize=11, fontweight='bold')
    ax_after.set_ylabel('Value', fontsize=9)
    ax_after.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('boxplot_comparison_before_after.png', dpi=150, bbox_inches='tight')
print("✓ Saved: boxplot_comparison_before_after.png")
plt.close()

# ============================================================================
# STEP 9: SAVE OUTLIER STATISTICS
# ============================================================================

print("\n" + "="*60)
print("SAVING OUTLIER STATISTICS")
print("="*60)

outlier_stats_df = pd.DataFrame(outlier_stats)
outlier_stats_df.to_csv('outlier_statistics.csv', index=False)
print("✓ Saved: outlier_statistics.csv")

print("\nOutlier Statistics Summary:")
print(outlier_stats_df.to_string(index=False))

# ============================================================================
# STEP 10: TRAIN/VALIDATION/TEST SPLIT
# ============================================================================

print("\n" + "="*60)
print("DATA SPLITTING")
print("="*60)

# First split: separate test set (20%)
X_temp, X_test, y_temp, y_test = train_test_split(
    X_clean, y, test_size=0.2, stratify=y, random_state=42
)

# Second split: separate validation set (20% of total = 25% of remaining)
val_size_adjusted = 0.2 / (1 - 0.2)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=val_size_adjusted, stratify=y_temp, random_state=42
)

print(f"\nTrain set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"  Class 0: {(y_train==0).sum()} ({(y_train==0).sum()/len(y_train)*100:.1f}%)")
print(f"  Class 1: {(y_train==1).sum()} ({(y_train==1).sum()/len(y_train)*100:.1f}%)")

print(f"\nValidation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"  Class 0: {(y_val==0).sum()} ({(y_val==0).sum()/len(y_val)*100:.1f}%)")
print(f"  Class 1: {(y_val==1).sum()} ({(y_val==1).sum()/len(y_val)*100:.1f}%)")

print(f"\nTest set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"  Class 0: {(y_test==0).sum()} ({(y_test==0).sum()/len(y_test)*100:.1f}%)")
print(f"  Class 1: {(y_test==1).sum()} ({(y_test==1).sum()/len(y_test)*100:.1f}%)")

# ============================================================================
# STEP 11: FEATURE SCALING
# ============================================================================

print("\n" + "="*60)
print("FEATURE SCALING")
print("="*60)

scaler = StandardScaler()

# Fit on training data only
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nScaler statistics (from training set):")
for i, col in enumerate(X_train.columns):
    print(f"  {col}:")
    print(f"    Mean: {scaler.mean_[i]:.2f}, Std: {scaler.scale_[i]:.2f}")

# Convert back to DataFrames
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

# ============================================================================
# STEP 12: SAVE PROCESSED DATA
# ============================================================================

print("\n" + "="*60)
print("SAVING PROCESSED DATA")
print("="*60)

# Save splits
X_train_scaled.to_csv('data_train_X.csv', index=False)
y_train.to_csv('data_train_y.csv', index=False)
X_val_scaled.to_csv('data_val_X.csv', index=False)
y_val.to_csv('data_val_y.csv', index=False)
X_test_scaled.to_csv('data_test_X.csv', index=False)
y_test.to_csv('data_test_y.csv', index=False)

print("\nData files saved:")
print("  - data_train_X.csv, data_train_y.csv")
print("  - data_val_X.csv, data_val_y.csv")
print("  - data_test_X.csv, data_test_y.csv")

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("  - scaler.pkl")

print("\nVisualization files saved:")
print("  - boxplot_before_outlier_treatment.png")
print("  - boxplot_after_outlier_treatment.png")
print("  - boxplot_comparison_before_after.png")

print("\nStatistics files saved:")
print("  - outlier_statistics.csv")

print("\n" + "="*60)
print("PREPROCESSING COMPLETE!")
print("="*60)

print("\n Summary:")
print(f"  • Total samples: {len(X)}")
print(f"  • Features: {len(feature_cols)}")
print(f"  • Outliers treated using IQR method (Q1 - 1.5*IQR, Q3 + 1.5*IQR)")
print(f"  • Train/Val/Test split: 60%/20%/20%")
print(f"  • Feature scaling: StandardScaler (mean=0, std=1)")

print("\n Ready for model training!")
print("   Next step: python 2_model_training_with_comparison.py")
print("="*60)