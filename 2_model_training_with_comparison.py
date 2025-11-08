"""
HealthNav: Model Training & Comparison (No Functions Version)
Step 2 - trains multiple models, compares them, and selects the best one
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Set random seed
np.random.seed(42)

print("\n" + "="*70)
print("HEALTHNAV: MODEL TRAINING & COMPARISON PIPELINE")
print("="*70)

# ============================================================================
# STEP 1: LOAD PREPROCESSED DATA
# ============================================================================

print("\n" + "="*70)
print("LOADING PREPROCESSED DATA")
print("="*70)

X_train = pd.read_csv('data_train_X.csv')
y_train = pd.read_csv('data_train_y.csv').values.ravel()
X_val = pd.read_csv('data_val_X.csv')
y_val = pd.read_csv('data_val_y.csv').values.ravel()
X_test = pd.read_csv('data_test_X.csv')
y_test = pd.read_csv('data_test_y.csv').values.ravel()

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# ============================================================================
# STEP 2: DEFINE MODELS TO COMPARE
# ============================================================================

print("\n" + "="*70)
print("DEFINING MODELS FOR COMPARISON")
print("="*70)

# Store all models and their configurations
models_to_test = {}

# 1. Logistic Regression
print("\n1. Logistic Regression")
models_to_test['Logistic Regression'] = {
    'model': LogisticRegression(random_state=42, max_iter=1000),
    'params': {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs'],
        'class_weight': ['balanced']
    }
}

# 2. Decision Tree
print("2. Decision Tree")
models_to_test['Decision Tree'] = {
    'model': DecisionTreeClassifier(random_state=42),
    'params': {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced']
    }
}

# 3. Random Forest
print("3. Random Forest")
models_to_test['Random Forest'] = {
    'model': RandomForestClassifier(random_state=42),
    'params': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'class_weight': ['balanced']
    }
}

# 4. Gradient Boosting
print("4. Gradient Boosting")
models_to_test['Gradient Boosting'] = {
    'model': GradientBoostingClassifier(random_state=42),
    'params': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5]
    }
}

# 5. Support Vector Machine
print("5. Support Vector Machine (SVM)")
models_to_test['SVM'] = {
    'model': SVC(probability=True, random_state=42),
    'params': {
        'C': [0.1, 1, 10],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto'],
        'class_weight': ['balanced']
    }
}

# 6. K-Nearest Neighbors
print("6. K-Nearest Neighbors")
models_to_test['KNN'] = {
    'model': KNeighborsClassifier(),
    'params': {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
}

# 7. Naive Bayes
print("7. Naive Bayes")
models_to_test['Naive Bayes'] = {
    'model': GaussianNB(),
    'params': {
        'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
    }
}

# 8. XGBoost (if available)
try:
    from xgboost import XGBClassifier
    print("8. XGBoost")
    models_to_test['XGBoost'] = {
        'model': XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'min_child_weight': [1, 3, 5],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
    }
    print("    XGBoost is available and will be tested")
except ImportError:
    print("8. XGBoost - NOT AVAILABLE (install with: pip install xgboost)")

# 9. LightGBM (if available)
try:
    from lightgbm import LGBMClassifier
    print("9. LightGBM")
    models_to_test['LightGBM'] = {
        'model': LGBMClassifier(random_state=42, verbose=-1),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7, -1],
            'num_leaves': [15, 31, 63],
            'min_child_samples': [10, 20, 30]
        }
    }
    print("    LightGBM is available and will be tested")
except ImportError:
    print("9. LightGBM - NOT AVAILABLE (install with: pip install lightgbm)")

# 10. AdaBoost
try:
    from sklearn.ensemble import AdaBoostClassifier
    print("10. AdaBoost")
    models_to_test['AdaBoost'] = {
        'model': AdaBoostClassifier(random_state=42),
        'params': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.5, 1.0],
            'algorithm': ['SAMME', 'SAMME.R']
        }
    }
except ImportError:
    print("10. AdaBoost - NOT AVAILABLE")

print(f"\nTotal models to compare: {len(models_to_test)}")

# ============================================================================
# STEP 3: TRAIN AND TUNE ALL MODELS
# ============================================================================

print("\n" + "="*70)
print("TRAINING ALL MODELS WITH CROSS-VALIDATION")
print("="*70)

# Setup cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store results
results_comparison = []
trained_models = {}

# Train each model
for model_name, model_config in models_to_test.items():
    print(f"\n{'='*70}")
    print(f"TRAINING: {model_name}")
    print(f"{'='*70}")
    
    start_time = time.time()
    
    # Grid search
    grid_search = GridSearchCV(
        estimator=model_config['model'],
        param_grid=model_config['params'],
        cv=cv,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=0
    )
    
    print(f"Training with 5-fold cross-validation...")
    grid_search.fit(X_train, y_train)
    
    training_time = time.time() - start_time
    
    print(f"\n✓ Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    # Store the best model
    trained_models[model_name] = grid_search.best_estimator_
    
    # Evaluate on validation set
    y_pred_val = grid_search.best_estimator_.predict(X_val)
    y_pred_proba_val = grid_search.best_estimator_.predict_proba(X_val)[:, 1]
    
    accuracy_val = accuracy_score(y_val, y_pred_val)
    precision_val = precision_score(y_val, y_pred_val)
    recall_val = recall_score(y_val, y_pred_val)
    f1_val = f1_score(y_val, y_pred_val)
    roc_auc_val = roc_auc_score(y_val, y_pred_proba_val)
    
    print(f"\nValidation Set Performance:")
    print(f"  Accuracy:  {accuracy_val:.4f}")
    print(f"  Precision: {precision_val:.4f}")
    print(f"  Recall:    {recall_val:.4f}")
    print(f"  F1-Score:  {f1_val:.4f}")
    print(f"  ROC-AUC:   {roc_auc_val:.4f}")
    
    # Store results
    results_comparison.append({
        'Model': model_name,
        'CV_ROC_AUC': grid_search.best_score_,
        'Val_Accuracy': accuracy_val,
        'Val_Precision': precision_val,
        'Val_Recall': recall_val,
        'Val_F1': f1_val,
        'Val_ROC_AUC': roc_auc_val,
        'Training_Time': training_time,
        'Best_Params': str(grid_search.best_params_)
    })

# ============================================================================
# STEP 4: COMPARE ALL MODELS
# ============================================================================

print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)

# Create comparison DataFrame
comparison_df = pd.DataFrame(results_comparison)

# Sort by validation ROC-AUC
comparison_df = comparison_df.sort_values('Val_ROC_AUC', ascending=False)

print("\n MODELS RANKED BY VALIDATION ROC-AUC:")
print("="*70)
print(comparison_df[['Model', 'Val_Accuracy', 'Val_Recall', 'Val_F1', 'Val_ROC_AUC', 'Training_Time']].to_string(index=False))

# Find best model
best_model_name = comparison_df.iloc[0]['Model']
best_model_roc_auc = comparison_df.iloc[0]['Val_ROC_AUC']

print(f"\n BEST MODEL: {best_model_name}")
print(f"   Validation ROC-AUC: {best_model_roc_auc:.4f}")

# ============================================================================
# STEP 5: DETAILED COMPARISON VISUALIZATIONS
# ============================================================================

print("\n" + "="*70)
print("GENERATING COMPARISON VISUALIZATIONS")
print("="*70)

# 1. Bar chart comparing all metrics
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

metrics = ['Val_Accuracy', 'Val_Recall', 'Val_F1', 'Val_ROC_AUC']
metric_names = ['Accuracy', 'Recall', 'F1-Score', 'ROC-AUC']

for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
    ax = axes[idx // 2, idx % 2]
    
    data = comparison_df.sort_values(metric, ascending=True)
    colors = ['green' if model == best_model_name else 'skyblue' for model in data['Model']]
    
    ax.barh(data['Model'], data[metric], color=colors)
    ax.set_xlabel(metric_name, fontsize=12, fontweight='bold')
    ax.set_title(f'Model Comparison: {metric_name}', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(data[metric]):
        ax.text(v + 0.01, i, f'{v:.3f}', va='center')

plt.tight_layout()
plt.savefig('model_comparison_metrics.png', dpi=150, bbox_inches='tight')
print("✓ Saved: model_comparison_metrics.png")
plt.close()

# 2. Training time comparison
plt.figure(figsize=(10, 6))
data = comparison_df.sort_values('Training_Time', ascending=True)
colors = ['green' if model == best_model_name else 'coral' for model in data['Model']]
plt.barh(data['Model'], data['Training_Time'], color=colors)
plt.xlabel('Training Time (seconds)', fontsize=12, fontweight='bold')
plt.title('Model Training Time Comparison', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
for i, v in enumerate(data['Training_Time']):
    plt.text(v + 0.5, i, f'{v:.1f}s', va='center')
plt.tight_layout()
plt.savefig('model_training_time.png', dpi=150, bbox_inches='tight')
print("✓ Saved: model_training_time.png")
plt.close()

# 3. ROC Curves for all models
plt.figure(figsize=(10, 8))
for model_name, model in trained_models.items():
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, y_pred_proba)
    auc = roc_auc_score(y_val, y_pred_proba)
    
    linestyle = '-' if model_name == best_model_name else '--'
    linewidth = 3 if model_name == best_model_name else 1.5
    
    plt.plot(fpr, tpr, linestyle=linestyle, linewidth=linewidth, label=f'{model_name} (AUC={auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curves - All Models (Validation Set)', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves_all_models.png', dpi=150, bbox_inches='tight')
print("✓ Saved: roc_curves_all_models.png")
plt.close()

# ============================================================================
# STEP 6: SELECT BEST MODEL AND EVALUATE ON TEST SET
# ============================================================================

print("\n" + "="*70)
print(f"FINAL EVALUATION: {best_model_name} (BEST MODEL)")
print("="*70)

best_model = trained_models[best_model_name]

# Evaluate on train set
print("\n TRAIN SET PERFORMANCE:")
y_pred_train = best_model.predict(X_train)
y_pred_proba_train = best_model.predict_proba(X_train)[:, 1]

accuracy_train = accuracy_score(y_train, y_pred_train)
precision_train = precision_score(y_train, y_pred_train)
recall_train = recall_score(y_train, y_pred_train)
f1_train = f1_score(y_train, y_pred_train)
roc_auc_train = roc_auc_score(y_train, y_pred_proba_train)

print(f"  Accuracy:  {accuracy_train:.4f}")
print(f"  Precision: {precision_train:.4f}")
print(f"  Recall:    {recall_train:.4f}")
print(f"  F1-Score:  {f1_train:.4f}")
print(f"  ROC-AUC:   {roc_auc_train:.4f}")

cm_train = confusion_matrix(y_train, y_pred_train)
print(f"\n  Confusion Matrix: TN={cm_train[0,0]}, FP={cm_train[0,1]}, FN={cm_train[1,0]}, TP={cm_train[1,1]}")

# Evaluate on validation set
print("\n VALIDATION SET PERFORMANCE:")
y_pred_val = best_model.predict(X_val)
y_pred_proba_val = best_model.predict_proba(X_val)[:, 1]

accuracy_val = accuracy_score(y_val, y_pred_val)
precision_val = precision_score(y_val, y_pred_val)
recall_val = recall_score(y_val, y_pred_val)
f1_val = f1_score(y_val, y_pred_val)
roc_auc_val = roc_auc_score(y_val, y_pred_proba_val)

print(f"  Accuracy:  {accuracy_val:.4f}")
print(f"  Precision: {precision_val:.4f}")
print(f"  Recall:    {recall_val:.4f}")
print(f"  F1-Score:  {f1_val:.4f}")
print(f"  ROC-AUC:   {roc_auc_val:.4f}")

cm_val = confusion_matrix(y_val, y_pred_val)
print(f"\n  Confusion Matrix: TN={cm_val[0,0]}, FP={cm_val[0,1]}, FN={cm_val[1,0]}, TP={cm_val[1,1]}")

# Evaluate on test set
print("\n TEST SET PERFORMANCE (FINAL UNSEEN DATA):")
y_pred_test = best_model.predict(X_test)
y_pred_proba_test = best_model.predict_proba(X_test)[:, 1]

accuracy_test = accuracy_score(y_test, y_pred_test)
precision_test = precision_score(y_test, y_pred_test)
recall_test = recall_score(y_test, y_pred_test)
f1_test = f1_score(y_test, y_pred_test)
roc_auc_test = roc_auc_score(y_test, y_pred_proba_test)
pr_auc_test = average_precision_score(y_test, y_pred_proba_test)

print(f"  Accuracy:  {accuracy_test:.4f}")
print(f"  Precision: {precision_test:.4f}")
print(f"  Recall:    {recall_test:.4f}")
print(f"  F1-Score:  {f1_test:.4f}")
print(f"  ROC-AUC:   {roc_auc_test:.4f}")
print(f"  PR-AUC:    {pr_auc_test:.4f}")

cm_test = confusion_matrix(y_test, y_pred_test)
print(f"\n  Confusion Matrix: TN={cm_test[0,0]}, FP={cm_test[0,1]}, FN={cm_test[1,0]}, TP={cm_test[1,1]}")

print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred_test, target_names=['No Diabetes', 'Diabetes']))

# ============================================================================
# STEP 7: FEATURE IMPORTANCE (IF AVAILABLE)
# ============================================================================

print("\n" + "="*70)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*70)

# Check if model has feature importance or coefficients
if hasattr(best_model, 'coef_'):
    # For linear models (Logistic Regression, SVM with linear kernel)
    coefficients = best_model.coef_[0]
    
    importance_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Coefficient': coefficients,
        'Abs_Coefficient': np.abs(coefficients)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print("\n Feature Coefficients (sorted by absolute value):")
    for idx, row in importance_df.iterrows():
        direction = "↑ increases" if row['Coefficient'] > 0 else "↓ decreases"
        print(f"  {row['Feature']:20s}: {row['Coefficient']:+.4f}  ({direction} risk)")

elif hasattr(best_model, 'feature_importances_'):
    # For tree-based models
    importances = best_model.feature_importances_
    
    importance_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\n Feature Importances (sorted by importance):")
    for idx, row in importance_df.iterrows():
        print(f"  {row['Feature']:20s}: {row['Importance']:.4f}")
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
    plt.xlabel('Importance', fontsize=12, fontweight='bold')
    plt.title(f'Feature Importance - {best_model_name}', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    print("\n✓ Saved: feature_importance.png")
    plt.close()

else:
    print("\n⚠️  Feature importance not available for this model type")

# ============================================================================
# STEP 8: BEST MODEL VISUALIZATIONS
# ============================================================================

print("\n" + "="*70)
print("GENERATING BEST MODEL VISUALIZATIONS")
print("="*70)

# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm_test, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'],
            cbar_kws={'label': 'Count'})
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.title(f'Confusion Matrix - {best_model_name} (Test Set)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('best_model_confusion_matrix.png', dpi=150, bbox_inches='tight')
print("✓ Saved: best_model_confusion_matrix.png")
plt.close()

# ROC Curve
plt.figure(figsize=(8, 6))
fpr_train, tpr_train, _ = roc_curve(y_train, y_pred_proba_train)
fpr_val, tpr_val, _ = roc_curve(y_val, y_pred_proba_val)
fpr_test, tpr_test, _ = roc_curve(y_test, y_pred_proba_test)

plt.plot(fpr_train, tpr_train, label=f'Train (AUC={roc_auc_train:.3f})', linewidth=2)
plt.plot(fpr_val, tpr_val, label=f'Validation (AUC={roc_auc_val:.3f})', linewidth=2)
plt.plot(fpr_test, tpr_test, label=f'Test (AUC={roc_auc_test:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title(f'ROC Curve - {best_model_name}', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('best_model_roc_curve.png', dpi=150, bbox_inches='tight')
print("✓ Saved: best_model_roc_curve.png")
plt.close()

# Precision-Recall Curve
plt.figure(figsize=(8, 6))
precision_train_curve, recall_train_curve, _ = precision_recall_curve(y_train, y_pred_proba_train)
precision_val_curve, recall_val_curve, _ = precision_recall_curve(y_val, y_pred_proba_val)
precision_test_curve, recall_test_curve, _ = precision_recall_curve(y_test, y_pred_proba_test)

pr_auc_train = average_precision_score(y_train, y_pred_proba_train)
pr_auc_val = average_precision_score(y_val, y_pred_proba_val)

plt.plot(recall_train_curve, precision_train_curve, label=f'Train (AP={pr_auc_train:.3f})', linewidth=2)
plt.plot(recall_val_curve, precision_val_curve, label=f'Validation (AP={pr_auc_val:.3f})', linewidth=2)
plt.plot(recall_test_curve, precision_test_curve, label=f'Test (AP={pr_auc_test:.3f})', linewidth=2)
plt.xlabel('Recall', fontsize=12, fontweight='bold')
plt.ylabel('Precision', fontsize=12, fontweight='bold')
plt.title(f'Precision-Recall Curve - {best_model_name}', fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('best_model_precision_recall_curve.png', dpi=150, bbox_inches='tight')
print("✓ Saved: best_model_precision_recall_curve.png")
plt.close()

# ============================================================================
# STEP 9: SAVE RESULTS
# ============================================================================

print("\n" + "="*70)
print("SAVING MODELS AND RESULTS")
print("="*70)

# Save the best model
with open('logistic_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f" Saved best model: logistic_model.pkl ({best_model_name})")

# Save comparison results
comparison_df.to_csv('model_comparison_results.csv', index=False)
print(" Saved: model_comparison_results.csv")

# Save feature importance if available
if hasattr(best_model, 'coef_') or hasattr(best_model, 'feature_importances_'):
    importance_df.to_csv('feature_importance.csv', index=False)
    print(" Saved: feature_importance.csv")

# Save all trained models
with open('all_trained_models.pkl', 'wb') as f:
    pickle.dump(trained_models, f)
print(" Saved: all_trained_models.pkl (all models for reference)")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("MODEL TRAINING & COMPARISON COMPLETE!")
print("="*70)

print(f"\n SELECTED MODEL: {best_model_name}")
print(f"\n Final Test Set Performance:")
print(f"  Accuracy:  {accuracy_test:.4f}")
print(f"  Recall:    {recall_test:.4f}")
print(f"  F1-Score:  {f1_test:.4f}")
print(f"  ROC-AUC:   {roc_auc_test:.4f}")

print(f"\n Top 3 Models by ROC-AUC:")
for i, row in comparison_df.head(3).iterrows():
    print(f"  {i+1}. {row['Model']}: {row['Val_ROC_AUC']:.4f}")

print("\n Next Steps:")
print("  1. Review comparison visualizations")
print("  2. Run calibration: python 3_calibration.py")
print("  3. Continue with the pipeline")

print("\n" + "="*70)