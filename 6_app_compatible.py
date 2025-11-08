"""
HealthNav: Flask API Backend (Compatible with All Models)
Step 6 - Web API for triage predictions
Compatible with multi-model training pipeline
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import json
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# ============================================================================
# LOAD MODEL AND CONFIGURATION AT STARTUP
# ============================================================================

print("\n" + "="*60)
print("HEALTHNAV: STARTING API SERVER")
print("="*60)

# Load calibrated model
try:
    with open('calibrated_model.pkl', 'rb') as f:
        calibrated_model = pickle.load(f)
    print(" Loaded calibrated_model.pkl")
    
    # Get model type
    model_type = type(calibrated_model).__name__
    print(f"  Model Type: {model_type}")
    
except FileNotFoundError:
    print(" Error: calibrated_model.pkl not found!")
    print("  Please run the training and calibration scripts first")
    exit(1)

# Load scaler
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print(" Loaded scaler.pkl")
except FileNotFoundError:
    print(" Error: scaler.pkl not found!")
    exit(1)

# Load thresholds
try:
    with open('thresholds.json', 'r') as f:
        thresholds = json.load(f)
    print(" Loaded thresholds.json")
    print(f"  τ_low:  {thresholds['tau_low']:.4f}")
    print(f"  τ_high: {thresholds['tau_high']:.4f}")
    
    # Check if we have model name info
    if 'model_name' in thresholds:
        model_name = thresholds['model_name']
        print(f"  Selected Model: {model_name}")
        print(f"  Calibration: {thresholds['calibration_method']}")
    else:
        model_name = "Unknown Model"
        print("  (Using legacy threshold format)")
        
except FileNotFoundError:
    print(" Error: thresholds.json not found!")
    exit(1)

# Check model compatibility
if not hasattr(calibrated_model, 'predict_proba'):
    print(" Error: Model does not support probability prediction!")
    print("  The model must have a predict_proba() method")
    exit(1)
else:
    print(" Model supports probability prediction")

feature_names = ['Age', 'BMI', 'BloodPressure', 'Glucose']

print("\n All models loaded successfully!")
print(f"\nUsing: {model_name if 'model_name' in thresholds else model_type}")

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'model_type': model_type,
        'model_name': model_name if 'model_name' in thresholds else model_type,
        'scaler_loaded': True,
        'thresholds_loaded': True
    })

@app.route('/triage', methods=['POST'])
def triage():
    """Main triage endpoint - works with any model type"""
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'success': False, 'error': 'No JSON data provided'}), 400
        
        # ====================================================================
        # VALIDATE INPUT
        # ====================================================================
        
        required_fields = ['age', 'height', 'weight', 'bp_systolic', 'bp_diastolic', 'glucose']
        
        # Check required fields
        for field in required_fields:
            if field not in data:
                return jsonify({'success': False, 'error': f'Missing required field: {field}'}), 400
        
        # Parse numeric fields
        try:
            age = float(data['age'])
            height = float(data['height'])
            weight = float(data['weight'])
            bp_systolic = float(data['bp_systolic'])
            bp_diastolic = float(data['bp_diastolic'])
            glucose = float(data['glucose'])
        except ValueError as e:
            return jsonify({'success': False, 'error': f'Invalid numeric value: {e}'}), 400
        
        # Validate ranges
        if not (0 < age < 120):
            return jsonify({'success': False, 'error': 'Age must be between 0 and 120'}), 400
        if not (0.5 < height < 3.0):
            return jsonify({'success': False, 'error': 'Height must be between 0.5m and 3.0m'}), 400
        if not (10 < weight < 500):
            return jsonify({'success': False, 'error': 'Weight must be between 10kg and 500kg'}), 400
        if not (50 < bp_systolic < 250):
            return jsonify({'success': False, 'error': 'Systolic BP must be between 50 and 250'}), 400
        if not (30 < bp_diastolic < 200):
            return jsonify({'success': False, 'error': 'Diastolic BP must be between 30 and 200'}), 400
        if not (20 < glucose < 600):
            return jsonify({'success': False, 'error': 'Glucose must be between 20 and 600 mg/dL'}), 400
        
        # Calculate BMI
        if height <= 0 or weight <= 0:
            return jsonify({'success': False, 'error': 'Height and weight must be positive'}), 400
        bmi = weight / (height ** 2)
        
        # Parse optional fields
        temperature = float(data.get('temperature', 37.0))
        heart_rate = float(data.get('heart_rate', 70))
        symptoms = data.get('symptoms', [])
        if not isinstance(symptoms, list):
            symptoms = []
        is_pregnant = data.get('is_pregnant', False)
        
        # ====================================================================
        # PREPARE FEATURES FOR ML MODEL
        # ====================================================================
        
        # Features: Age, BMI, BloodPressure (diastolic), Glucose
        features = np.array([[age, bmi, bp_diastolic, glucose]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Get calibrated probability
        try:
            risk_probability = calibrated_model.predict_proba(features_scaled)[0, 1]
        except Exception as e:
            return jsonify({'success': False, 'error': f'Prediction error: {str(e)}'}), 500
        
        # ====================================================================
        # CHECK FOR RED FLAGS (SAFETY RULES)
        # ====================================================================
        
        triggered_rules = []
        has_red_flag = False
        red_flag_triage = None
        
        # EMERGENCY-LEVEL RED FLAGS
        
        # Critical cardiac symptoms
        if 'chest_pain' in symptoms:
            triggered_rules.append("Chest pain detected - potential cardiac emergency")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        if not has_red_flag and 'shortness_of_breath' in symptoms and 'chest_pain' in symptoms:
            triggered_rules.append("Chest pain + shortness of breath - critical cardiac symptoms")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # Neurological emergencies
        if not has_red_flag and ('confusion' in symptoms or 'altered_consciousness' in symptoms):
            triggered_rules.append("Altered consciousness/confusion - potential neurological emergency")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        if not has_red_flag and ('one_sided_weakness' in symptoms or 'facial_drooping' in symptoms):
            triggered_rules.append("Stroke symptoms detected (weakness/facial drooping)")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # Hypertensive crisis
        if not has_red_flag and (bp_systolic >= 180 or bp_diastolic >= 120):
            triggered_rules.append(f"Hypertensive crisis (BP: {bp_systolic}/{bp_diastolic})")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # Very high fever
        if not has_red_flag and temperature > 39.5:
            triggered_rules.append(f"Very high fever ({temperature}°C) - potential severe infection")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # Diabetic emergency
        if not has_red_flag and glucose > 250 and ('vomiting' in symptoms or 'confusion' in symptoms):
            triggered_rules.append(f"High glucose ({glucose}) + vomiting/confusion - possible DKA")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # Pregnancy complications
        if not has_red_flag and is_pregnant and 'heavy_bleeding' in symptoms:
            triggered_rules.append("Pregnancy + heavy bleeding")
            has_red_flag = True
            red_flag_triage = "EMERGENCY"
        
        # URGENT-LEVEL RED FLAGS
        
        if not has_red_flag and 'severe_shortness_of_breath' in symptoms:
            triggered_rules.append("Severe shortness of breath")
            has_red_flag = True
            red_flag_triage = "URGENT"
        
        if not has_red_flag and (bp_systolic >= 160 or bp_diastolic >= 100):
            triggered_rules.append(f"Stage 2 hypertension (BP: {bp_systolic}/{bp_diastolic})")
            has_red_flag = True
            red_flag_triage = "URGENT"
        
        if not has_red_flag and temperature > 38.5:
            triggered_rules.append(f"High fever ({temperature}°C)")
            has_red_flag = True
            red_flag_triage = "URGENT"
        
        if not has_red_flag and glucose >= 200:
            triggered_rules.append(f"Very high glucose level ({glucose} mg/dL)")
            has_red_flag = True
            red_flag_triage = "URGENT"
        
        # Multiple concerning symptoms
        if not has_red_flag:
            concerning_symptoms = ['dizziness', 'severe_headache', 'difficulty_breathing',
                                  'persistent_vomiting', 'severe_abdominal_pain']
            present_concerning = [s for s in concerning_symptoms if s in symptoms]
            if len(present_concerning) >= 2:
                triggered_rules.append(f"Multiple concerning symptoms: {', '.join(present_concerning)}")
                has_red_flag = True
                red_flag_triage = "URGENT"
        
        # ====================================================================
        # DETERMINE RISK LEVEL AND TRIAGE
        # ====================================================================
        
        # Classify risk level based on probability
        if risk_probability < thresholds['tau_low']:
            risk_level = 'Low'
        elif risk_probability < thresholds['tau_high']:
            risk_level = 'Moderate'
        else:
            risk_level = 'High'
        
        # Map to triage (red flags override ML)
        if has_red_flag:
            final_triage = red_flag_triage
        else:
            if risk_level == 'Low':
                final_triage = 'ROUTINE'
            elif risk_level == 'Moderate':
                final_triage = 'SOON'
            else:
                final_triage = 'URGENT'
        
        # ====================================================================
        # GENERATE EXPLANATION
        # ====================================================================
        
        # Primary message
        if triggered_rules:
            primary_message = f"⚠️ Critical symptoms detected: {triggered_rules[0]}"
            reasoning = "Safety rules override ML prediction due to urgent medical concerns."
        else:
            if risk_level == 'Low':
                primary_message = f"Low diabetes/glycemic risk ({risk_probability*100:.1f}% probability)"
            elif risk_level == 'Moderate':
                primary_message = f"Moderate diabetes/glycemic risk ({risk_probability*100:.1f}% probability)"
            else:
                primary_message = f"High diabetes/glycemic risk ({risk_probability*100:.1f}% probability)"
            
            # Contributing factors
            factors = []
            if glucose > 140:
                factors.append(f"elevated glucose ({glucose:.0f} mg/dL)")
            if bmi > 30:
                factors.append(f"BMI in obese range ({bmi:.1f})")
            if bp_diastolic > 90:
                factors.append(f"elevated blood pressure ({bp_diastolic:.0f} diastolic)")
            if age > 45:
                factors.append(f"age {age:.0f}+")
            
            if factors:
                reasoning = f"Key factors: {', '.join(factors)}"
            else:
                reasoning = "Based on overall health profile analysis"
        
        # Triage message
        triage_messages = {
            'ROUTINE': "Schedule a routine checkup with your primary care provider within the next few weeks.",
            'SOON': "Seek medical attention soon (within 1-3 days). Contact your doctor's office.",
            'URGENT': "Seek urgent medical attention today. Visit urgent care or your doctor immediately.",
            'EMERGENCY': "🚨 CALL EMERGENCY SERVICES (911) OR GO TO THE EMERGENCY ROOM IMMEDIATELY."
        }
        triage_message = triage_messages.get(final_triage, triage_messages['ROUTINE'])
        
        # Contributing factors for response
        contributing_factors = []
        if not triggered_rules:
            if glucose > 140:
                contributing_factors.append(f"Elevated glucose: {glucose:.0f} mg/dL (normal: 70-100)")
            if bmi > 30:
                contributing_factors.append(f"BMI: {bmi:.1f} (obese range, normal: 18.5-24.9)")
            if bp_diastolic > 90:
                contributing_factors.append(f"High blood pressure: {bp_systolic:.0f}/{bp_diastolic:.0f} (normal: <120/80)")
            if age > 45:
                contributing_factors.append(f"Age {age:.0f} (diabetes risk increases with age)")
        
        # ====================================================================
        # BUILD RESPONSE
        # ====================================================================
        
        response = {
            'success': True,
            'patient_data': {
                'age': age,
                'bmi': round(bmi, 2),
                'bp': f"{bp_systolic:.0f}/{bp_diastolic:.0f}",
                'glucose': glucose
            },
            'risk_level': risk_level,
            'risk_probability': float(risk_probability),
            'triage': final_triage,
            'primary_message': primary_message,
            'triage_message': triage_message,
            'reasoning': reasoning,
            'triggered_rules': triggered_rules,
            'has_red_flags': has_red_flag,
            'contributing_factors': contributing_factors,
            'model_info': {
                'name': model_name if 'model_name' in thresholds else model_type,
                'type': model_type
            },
            'disclaimers': {
                'en': "⚠️ EDUCATIONAL TOOL ONLY - NOT MEDICAL ADVICE. This is a prototype screening tool for educational purposes. It does not diagnose diseases or replace professional medical evaluation. Always consult qualified healthcare providers for medical decisions."
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'success': False, 'error': f'Internal server error: {str(e)}'}), 500

@app.route('/info', methods=['GET'])
def info():
    """Get information about the model"""
    return jsonify({
        'success': True,
        'model_info': {
            'name': model_name if 'model_name' in thresholds else model_type,
            'type': model_type,
            'features': feature_names,
            'calibration_method': thresholds.get('calibration_method', 'unknown')
        },
        'thresholds': {
            'tau_low': thresholds['tau_low'],
            'tau_high': thresholds['tau_high']
        },
        'risk_bands': {
            'Low': f'probability < {thresholds["tau_low"]:.3f}',
            'Moderate': f'{thresholds["tau_low"]:.3f} ≤ probability < {thresholds["tau_high"]:.3f}',
            'High': f'probability ≥ {thresholds["tau_high"]:.3f}'
        }
    })

@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    """Return list of symptoms for UI"""
    symptoms_list = {
        'emergency': [
            {'id': 'chest_pain', 'label': 'Chest Pain'},
            {'id': 'shortness_of_breath', 'label': 'Shortness of Breath'},
            {'id': 'confusion', 'label': 'Confusion/Altered Consciousness'},
            {'id': 'one_sided_weakness', 'label': 'One-sided Weakness'},
            {'id': 'facial_drooping', 'label': 'Facial Drooping'}
        ],
        'urgent': [
            {'id': 'severe_shortness_of_breath', 'label': 'Severe Shortness of Breath'},
            {'id': 'severe_headache', 'label': 'Severe Headache'},
            {'id': 'severe_abdominal_pain', 'label': 'Severe Abdominal Pain'},
            {'id': 'persistent_vomiting', 'label': 'Persistent Vomiting'},
            {'id': 'heavy_bleeding', 'label': 'Heavy Bleeding'}
        ],
        'concerning': [
            {'id': 'dizziness', 'label': 'Dizziness'},
            {'id': 'difficulty_breathing', 'label': 'Difficulty Breathing'},
            {'id': 'headache', 'label': 'Headache'},
            {'id': 'nausea', 'label': 'Nausea'},
            {'id': 'fatigue', 'label': 'Fatigue'},
            {'id': 'vomiting', 'label': 'Vomiting'}
        ]
    }
    
    return jsonify({'success': True, 'symptoms': symptoms_list})

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

# ============================================================================
# START SERVER
# ============================================================================

print("\n" + "="*60)
print("API ENDPOINTS:")
print("="*60)
print("  GET  /health      - Health check")
print("  POST /triage      - Main triage endpoint")
print("  GET  /info        - Model information")
print("  GET  /symptoms    - Available symptoms list")
print("\n" + "="*60)
print("Ready to accept requests!")
print("="*60)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)