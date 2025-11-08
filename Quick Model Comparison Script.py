"""
Quick Model Comparison Summary
Run this to see a quick summary: python quick_model_summary.py
"""

import pandas as pd
import numpy as np

print("\n" + "="*80)
print(" " * 20 + " HEALTHNAV MODEL COMPARISON SUMMARY")
print("="*80)

# Load results
try:
    comparison_df = pd.read_csv('model_comparison_results.csv')
    comparison_df = comparison_df.sort_values('Val_ROC_AUC', ascending=False)
except FileNotFoundError:
    print("\n Error: model_comparison_results.csv not found!")
    print("   Please run 2_model_training_with_comparison.py first")
    exit(1)

# Get best model
best_model = comparison_df.iloc[0]
best_name = best_model['Model']
best_roc = best_model['Val_ROC_AUC']

print(f"\n WINNER: {best_name}")
print(f"   ROC-AUC: {best_roc:.4f}")
print(f"   Accuracy: {best_model['Val_Accuracy']:.4f}")
print(f"   Recall: {best_model['Val_Recall']:.4f}")
print(f"   F1-Score: {best_model['Val_F1']:.4f}")
print(f"   Training Time: {best_model['Training_Time']:.2f}s")

print("\n" + "-"*80)
print(" LEADERBOARD (Ranked by Validation ROC-AUC)")
print("-"*80)

# Print leaderboard
print(f"{'Rank':<6} {'Model':<25} {'ROC-AUC':<10} {'Accuracy':<10} {'Recall':<10} {'F1':<10}")
print("-"*80)

for idx, row in comparison_df.iterrows():
    rank = idx + 1
    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
    
    print(f"{medal} #{rank:<3} {row['Model']:<25} {row['Val_ROC_AUC']:<10.4f} "
          f"{row['Val_Accuracy']:<10.4f} {row['Val_Recall']:<10.4f} {row['Val_F1']:<10.4f}")

print("-"*80)

# Statistics
print("\n STATISTICS")
print("-"*80)
print(f"Total Models Compared: {len(comparison_df)}")
print(f"Average ROC-AUC: {comparison_df['Val_ROC_AUC'].mean():.4f}")
print(f"Best ROC-AUC: {comparison_df['Val_ROC_AUC'].max():.4f}")
print(f"Worst ROC-AUC: {comparison_df['Val_ROC_AUC'].min():.4f}")
print(f"ROC-AUC Range: {comparison_df['Val_ROC_AUC'].max() - comparison_df['Val_ROC_AUC'].min():.4f}")

print(f"\nAverage Accuracy: {comparison_df['Val_Accuracy'].mean():.4f}")
print(f"Average Recall: {comparison_df['Val_Recall'].mean():.4f}")
print(f"Average F1-Score: {comparison_df['Val_F1'].mean():.4f}")

print(f"\nTotal Training Time: {comparison_df['Training_Time'].sum():.2f}s ({comparison_df['Training_Time'].sum()/60:.2f} minutes)")
print(f"Fastest Model: {comparison_df.loc[comparison_df['Training_Time'].idxmin(), 'Model']} ({comparison_df['Training_Time'].min():.2f}s)")
print(f"Slowest Model: {comparison_df.loc[comparison_df['Training_Time'].idxmax(), 'Model']} ({comparison_df['Training_Time'].max():.2f}s)")

# Performance categories
print("\n PERFORMANCE CATEGORIES")
print("-"*80)

excellent = comparison_df[comparison_df['Val_ROC_AUC'] >= 0.85]
good = comparison_df[(comparison_df['Val_ROC_AUC'] >= 0.80) & (comparison_df['Val_ROC_AUC'] < 0.85)]
fair = comparison_df[(comparison_df['Val_ROC_AUC'] >= 0.75) & (comparison_df['Val_ROC_AUC'] < 0.80)]
poor = comparison_df[comparison_df['Val_ROC_AUC'] < 0.75]

print(f"Excellent (ROC-AUC ≥ 0.85): {len(excellent)} models")
if len(excellent) > 0:
    print(f"   → {', '.join(excellent['Model'].tolist())}")

print(f"Good (0.80 ≤ ROC-AUC < 0.85): {len(good)} models")
if len(good) > 0:
    print(f"   → {', '.join(good['Model'].tolist())}")

print(f"Fair (0.75 ≤ ROC-AUC < 0.80): {len(fair)} models")
if len(fair) > 0:
    print(f"   → {', '.join(fair['Model'].tolist())}")

print(f"Needs Improvement (ROC-AUC < 0.75): {len(poor)} models")
if len(poor) > 0:
    print(f"   → {', '.join(poor['Model'].tolist())}")

# Recommendations
print("\n RECOMMENDATIONS")
print("-"*80)

top_3 = comparison_df.head(3)

print(f"1. Deploy: {best_name}")
print(f"   • Highest ROC-AUC score: {best_roc:.4f}")
print(f"   • Best balance of all metrics")
print(f"   • Recommended for production use")

if len(comparison_df) >= 2:
    second_best = comparison_df.iloc[1]
    print(f"\n2. Backup Option: {second_best['Model']}")
    print(f"   • ROC-AUC: {second_best['Val_ROC_AUC']:.4f}")
    print(f"   • Consider if {best_name} has issues")

# Check for high recall model
best_recall_idx = comparison_df['Val_Recall'].idxmax()
best_recall_model = comparison_df.loc[best_recall_idx]

if best_recall_model['Model'] != best_name:
    print(f"\n3. High Recall Alternative: {best_recall_model['Model']}")
    print(f"   • Recall: {best_recall_model['Val_Recall']:.4f}")
    print(f"   • Use if catching all positive cases is critical")
    print(f"   • ROC-AUC: {best_recall_model['Val_ROC_AUC']:.4f}")

# Model type insights
print("\n MODEL TYPE INSIGHTS")
print("-"*80)

# Group by model families
ensemble_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'AdaBoost']
linear_models = ['Logistic Regression', 'SVM']
tree_models = ['Decision Tree']
other_models = ['KNN', 'Naive Bayes']

ensemble_avg = comparison_df[comparison_df['Model'].isin(ensemble_models)]['Val_ROC_AUC'].mean()
linear_avg = comparison_df[comparison_df['Model'].isin(linear_models)]['Val_ROC_AUC'].mean()
tree_avg = comparison_df[comparison_df['Model'].isin(tree_models)]['Val_ROC_AUC'].mean()
other_avg = comparison_df[comparison_df['Model'].isin(other_models)]['Val_ROC_AUC'].mean()

if not np.isnan(ensemble_avg):
    print(f"Ensemble Methods (RF, GB, XGB, LGBM, AB): Avg ROC-AUC = {ensemble_avg:.4f}")
if not np.isnan(linear_avg):
    print(f"Linear Models (LR, SVM): Avg ROC-AUC = {linear_avg:.4f}")
if not np.isnan(tree_avg):
    print(f"Single Tree: Avg ROC-AUC = {tree_avg:.4f}")
if not np.isnan(other_avg):
    print(f"Other Methods (KNN, NB): Avg ROC-AUC = {other_avg:.4f}")

# Final verdict
print("\n" + "="*80)
print(" FINAL VERDICT")
print("="*80)
print(f"The {best_name} model has been selected and saved as 'logistic_model.pkl'")
print(f"This model will be used for the rest of the HealthNav pipeline.")
print(f"\nNext steps:")
print(f"  1. Review visualizations in the current directory")
print(f"  2. Run: python generate_model_report.py (for HTML report)")
print(f"  3. Continue pipeline: python 3_calibration.py")
print("="*80 + "\n")
