"""
HealthNav: Model Calibration & Threshold Optimization (No Functions Version)
Step 3 - calibrates probabilities and finds optimal thresholds
Compatible with multi-model training script
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, precision_recall_curve
import matplotlib.pyplot as plt

np.random.seed(42)

print("\n" + "="*60)
print("HEALTHNAV: CALIBRATION & THRESHOLDING PIPELINE")
print("="*60)

# ============================================================================
# STEP 1: LOAD MODEL AND DATA
# ============================================================================

print("\n" + "="*60)
print("LOADING MODEL AND DATA")
print("="*60)

# Load the best model (saved as logistic_model.pkl by training script)
try:
    with open('logistic_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print(" Loaded: logistic_model.pkl")
    
    # Try to get model name/type
    model_name = type(model).__name__
    print(f"  Model Type: {model_name}")
    
except FileNotFoundError:
    print(" Error: logistic_model.pkl not found!")
    print("  Please run 2_model_training_with_comparison.py first")
    exit(1)

# Load comparison results to see which model was selected
try:
    comparison_df = pd.read_csv('model_comparison_results.csv')
    best_model_name = comparison_df.sort_values('Val_ROC_AUC', ascending=False).iloc[0]['Model']
    best_roc_auc = comparison_df.sort_values('Val_ROC_AUC', ascending=False).iloc[0]['Val_ROC_AUC']
    print(f"  Selected Model: {best_model_name}")
    print(f"  Validation ROC-AUC: {best_roc_auc:.4f}")
except FileNotFoundError:
    print("  (Comparison results not found - continuing anyway)")
    best_model_name = model_name

# Load validation and test sets
X_val = pd.read_csv('data_val_X.csv')
y_val = pd.read_csv('data_val_y.csv').values.ravel()
X_test = pd.read_csv('data_test_X.csv')
y_test = pd.read_csv('data_test_y.csv').values.ravel()

print(f"\nValidation set: {X_val.shape}")
print(f"Test set: {X_test.shape}")

# ============================================================================
# STEP 2: CHECK IF MODEL SUPPORTS PROBABILITY PREDICTION
# ============================================================================

print("\n" + "="*60)
print("CHECKING MODEL CAPABILITIES")
print("="*60)

# Check if model has predict_proba
if not hasattr(model, 'predict_proba'):
    print(" Error: Model does not support probability prediction!")
    print("  Some models (like SVM with certain kernels) don't output probabilities.")
    print("  The selected model must have predict_proba() method.")
    exit(1)
else:
    print(" Model supports probability prediction")

# Test prediction
try:
    test_proba = model.predict_proba(X_val[:5])
    print(f" Probability prediction working (shape: {test_proba.shape})")
except Exception as e:
    print(f" Error testing predictions: {e}")
    exit(1)

# ============================================================================
# STEP 3: CALIBRATE MODEL (SIGMOID METHOD)
# ============================================================================

print("\n" + "="*60)
print("MODEL CALIBRATION - SIGMOID")
print("="*60)

calibrated_model_sigmoid = CalibratedClassifierCV(
    model,
    method='sigmoid',
    cv='prefit'
)

print("\nFitting sigmoid calibration on validation set...")
calibrated_model_sigmoid.fit(X_val, y_val)
print(" Calibration complete!")

# ============================================================================
# STEP 4: EVALUATE CALIBRATION (SIGMOID)
# ============================================================================

print("\n" + "="*60)
print("CALIBRATION EVALUATION")
print("="*60)

# Get probabilities
y_prob_uncalibrated = model.predict_proba(X_test)[:, 1]
y_prob_calibrated_sigmoid = calibrated_model_sigmoid.predict_proba(X_test)[:, 1]

# Brier scores
brier_uncalibrated = brier_score_loss(y_test, y_prob_uncalibrated)
brier_calibrated_sigmoid = brier_score_loss(y_test, y_prob_calibrated_sigmoid)

print("\nBrier Score (lower is better):")
print(f"  Uncalibrated: {brier_uncalibrated:.4f}")
print(f"  Calibrated:   {brier_calibrated_sigmoid:.4f}")
print(f"  Improvement:  {(brier_uncalibrated - brier_calibrated_sigmoid):.4f}")

if brier_calibrated_sigmoid < brier_uncalibrated:
    print("   Calibration improved the model!")
else:
    print("  ️ Calibration did not improve Brier score")

# ============================================================================
# STEP 5: TRY ISOTONIC CALIBRATION IF SIGMOID NOT GOOD
# ============================================================================

if brier_calibrated_sigmoid > brier_uncalibrated:
    print("\n" + "="*60)
    print("TRYING ISOTONIC CALIBRATION")
    print("="*60)
    
    print("\nSigmoid calibration didn't improve Brier score. Trying isotonic...")
    
    calibrated_model_isotonic = CalibratedClassifierCV(
        model,
        method='isotonic',
        cv='prefit'
    )
    
    calibrated_model_isotonic.fit(X_val, y_val)
    y_prob_calibrated_isotonic = calibrated_model_isotonic.predict_proba(X_test)[:, 1]
    brier_calibrated_isotonic = brier_score_loss(y_test, y_prob_calibrated_isotonic)
    
    print(f"Isotonic Brier Score: {brier_calibrated_isotonic:.4f}")
    
    # Use whichever is better
    if brier_calibrated_isotonic < brier_calibrated_sigmoid:
        print("\n Isotonic calibration is better. Using isotonic.")
        calibrated_model = calibrated_model_isotonic
        y_prob_calibrated = y_prob_calibrated_isotonic
        final_method = 'isotonic'
        brier_final = brier_calibrated_isotonic
    else:
        print("\n Sigmoid calibration is better. Using sigmoid.")
        calibrated_model = calibrated_model_sigmoid
        y_prob_calibrated = y_prob_calibrated_sigmoid
        final_method = 'sigmoid'
        brier_final = brier_calibrated_sigmoid
else:
    calibrated_model = calibrated_model_sigmoid
    y_prob_calibrated = y_prob_calibrated_sigmoid
    final_method = 'sigmoid'
    brier_final = brier_calibrated_sigmoid

print(f"\nFinal calibration method: {final_method}")
print(f"Final Brier Score: {brier_final:.4f}")

# ============================================================================
# STEP 6: PLOT CALIBRATION CURVE
# ============================================================================

print("\n" + "="*60)
print("GENERATING CALIBRATION CURVE")
print("="*60)

fig, ax = plt.subplots(figsize=(8, 8))

# Perfect calibration line
ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)

# Uncalibrated
fraction_of_positives_uncal, mean_predicted_value_uncal = calibration_curve(
    y_test, y_prob_uncalibrated, n_bins=10, strategy='uniform'
)
ax.plot(mean_predicted_value_uncal, fraction_of_positives_uncal,
        's-', label=f'Uncalibrated (Brier={brier_uncalibrated:.3f})', linewidth=2)

# Calibrated
fraction_of_positives_cal, mean_predicted_value_cal = calibration_curve(
    y_test, y_prob_calibrated, n_bins=10, strategy='uniform'
)
ax.plot(mean_predicted_value_cal, fraction_of_positives_cal,
        'o-', label=f'Calibrated (Brier={brier_final:.3f})', linewidth=2)

ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
ax.set_title(f'Calibration Curve - {best_model_name}\nReliability Diagram', fontsize=14, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('calibration_curve.png', dpi=150, bbox_inches='tight')
print("\n Saved: calibration_curve.png")
plt.close()

# ============================================================================
# STEP 7: FIND OPTIMAL THRESHOLDS
# ============================================================================

print("\n" + "="*60)
print("FINDING OPTIMAL THRESHOLDS")
print("="*60)

# Get calibrated probabilities on validation set
y_prob_val = calibrated_model.predict_proba(X_val)[:, 1]

# Calculate precision-recall curve
precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)

# Find tau_high: prioritize recall (want to catch most positive cases)
target_recall = 0.80
high_threshold_idx = np.where(recalls >= target_recall)[0]

if len(high_threshold_idx) > 0:
    # Among thresholds with sufficient recall, pick one with best precision
    best_idx = high_threshold_idx[np.argmax(precisions[high_threshold_idx])]
    tau_high = thresholds[best_idx]
    recall_at_high = recalls[best_idx]
    precision_at_high = precisions[best_idx]
else:
    # Fallback: use threshold that gives best F1 score
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    tau_high = thresholds[best_idx]
    recall_at_high = recalls[best_idx]
    precision_at_high = precisions[best_idx]

print(f"\nHigh Risk Threshold (tau_high):")
print(f"  Threshold: {tau_high:.4f}")
print(f"  Recall:    {recall_at_high:.4f}")
print(f"  Precision: {precision_at_high:.4f}")

# Find tau_low: balance precision and recall
min_precision = 0.30

# Trim arrays to match (precision-recall curve returns len+1)
precisions_trimmed = precisions[:-1]
recalls_trimmed = recalls[:-1]
f1_scores = 2 * (precisions_trimmed * recalls_trimmed) / (precisions_trimmed + recalls_trimmed + 1e-10)

# Find threshold where precision >= min_precision and threshold < tau_high
valid_idx = np.where((precisions_trimmed >= min_precision) & (thresholds < tau_high))[0]

if len(valid_idx) > 0:
    best_low_idx = valid_idx[np.argmax(f1_scores[valid_idx])]
    tau_low = thresholds[best_low_idx]
    recall_at_low = recalls_trimmed[best_low_idx]
    precision_at_low = precisions_trimmed[best_low_idx]
else:
    # Fallback: use 40% of tau_high
    tau_low = tau_high * 0.4
    closest_idx = np.argmin(np.abs(thresholds - tau_low))
    tau_low = thresholds[closest_idx]
    recall_at_low = recalls_trimmed[closest_idx] if closest_idx < len(recalls_trimmed) else recalls_trimmed[-1]
    precision_at_low = precisions_trimmed[closest_idx] if closest_idx < len(precisions_trimmed) else precisions_trimmed[-1]

print(f"\nLow Risk Threshold (tau_low):")
print(f"  Threshold: {tau_low:.4f}")
print(f"  Recall:    {recall_at_low:.4f}")
print(f"  Precision: {precision_at_low:.4f}")

print(f"\nRisk Band Mapping:")
print(f"  Low Risk:      p < {tau_low:.4f}")
print(f"  Moderate Risk: {tau_low:.4f} ≤ p < {tau_high:.4f}")
print(f"  High Risk:     p ≥ {tau_high:.4f}")

# ============================================================================
# STEP 8: EVALUATE THRESHOLDING ON TEST SET
# ============================================================================

print("\n" + "="*60)
print("EVALUATING RISK BANDS")
print("="*60)

# Get probabilities on test set
y_prob_test = calibrated_model.predict_proba(X_test)[:, 1]

# Classify into risk bands
risk_bands = np.zeros(len(y_prob_test), dtype=int)
risk_bands[y_prob_test >= tau_high] = 2  # High
risk_bands[(y_prob_test >= tau_low) & (y_prob_test < tau_high)] = 1  # Moderate
risk_bands[y_prob_test < tau_low] = 0  # Low

# Count distribution
print("\nRisk Band Distribution:")
for band, label in enumerate(['Low', 'Moderate', 'High']):
    count = np.sum(risk_bands == band)
    pct = count / len(risk_bands) * 100
    if count > 0:
        positive_rate = np.sum(y_test[risk_bands == band]) / count
    else:
        positive_rate = 0
    print(f"  {label:10s}: {count:3d} ({pct:5.1f}%) - {positive_rate*100:.1f}% actual positives")

# Performance by risk band
print("\nPerformance Analysis:")

# High risk
high_risk_mask = risk_bands == 2
if np.sum(high_risk_mask) > 0:
    high_risk_recall = np.sum(y_test[high_risk_mask]) / np.sum(y_test)
    high_risk_precision = np.sum(y_test[high_risk_mask]) / np.sum(high_risk_mask)
    print(f"  High Risk:")
    print(f"    Captures {high_risk_recall*100:.1f}% of all positive cases (recall)")
    print(f"    {high_risk_precision*100:.1f}% of High predictions are correct (precision)")

# Low risk
low_risk_mask = risk_bands == 0
if np.sum(low_risk_mask) > 0:
    low_risk_false_neg_rate = np.sum(y_test[low_risk_mask]) / np.sum(low_risk_mask)
    print(f"  Low Risk:")
    print(f"    {low_risk_false_neg_rate*100:.1f}% of Low predictions are false negatives")
    print(f"    {(1-low_risk_false_neg_rate)*100:.1f}% correctly identified as low risk")

# ============================================================================
# STEP 9: VISUALIZE THRESHOLDS
# ============================================================================

print("\n" + "="*60)
print("GENERATING THRESHOLD VISUALIZATION")
print("="*60)

fig, ax = plt.subplots(figsize=(10, 6))

# Plot precision-recall curve
ax.plot(recalls_trimmed, precisions_trimmed, 'b-', linewidth=2, label='Precision-Recall Curve')

# Mark the thresholds
# Find closest points in curve for visualization
idx_low = np.argmin(np.abs(thresholds - tau_low))
idx_high = np.argmin(np.abs(thresholds - tau_high))

ax.plot(recalls_trimmed[idx_low], precisions_trimmed[idx_low], 'go', markersize=12, 
        label=f'τ_low = {tau_low:.3f}', zorder=5)
ax.plot(recalls_trimmed[idx_high], precisions_trimmed[idx_high], 'ro', markersize=12, 
        label=f'τ_high = {tau_high:.3f}', zorder=5)

ax.set_xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
ax.set_title(f'Threshold Selection - {best_model_name}', fontsize=14, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('threshold_selection.png', dpi=150, bbox_inches='tight')
print(" Saved: threshold_selection.png")
plt.close()

# ============================================================================
# STEP 10: SAVE CALIBRATED MODEL AND THRESHOLDS
# ============================================================================

print("\n" + "="*60)
print("SAVING CALIBRATED MODEL AND THRESHOLDS")
print("="*60)

with open('calibrated_model.pkl', 'wb') as f:
    pickle.dump(calibrated_model, f)
print(" Saved: calibrated_model.pkl")

# Save thresholds and metadata
config = {
    'tau_low': float(tau_low),
    'tau_high': float(tau_high),
    'calibration_method': final_method,
    'model_name': best_model_name,
    'brier_score': float(brier_final),
    'brier_uncalibrated': float(brier_uncalibrated),
    'recall_at_high': float(recall_at_high),
    'precision_at_high': float(precision_at_high),
    'recall_at_low': float(recall_at_low),
    'precision_at_low': float(precision_at_low)
}

with open('thresholds.json', 'w') as f:
    json.dump(config, f, indent=2)
print(" Saved: thresholds.json")

print("\n" + "="*60)
print("CALIBRATION COMPLETE!")
print("="*60)
print(f"\nModel: {best_model_name}")
print(f"Calibration Method: {final_method}")
print(f"Brier Score: {brier_final:.4f}")
print(f"\nThresholds:")
print(f"  τ_low:  {tau_low:.4f} (Low vs Moderate)")
print(f"  τ_high: {tau_high:.4f} (Moderate vs High)")
print(f"\n Next step: python 4_safety_rules_no_functions.py")
print("="*60)