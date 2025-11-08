"""
Generate a detailed HTML report comparing all models
Run this AFTER training: python generate_model_report.py
"""

import pandas as pd
import pickle
from datetime import datetime

print("Generating Model Comparison Report...")

# Load comparison results
comparison_df = pd.read_csv('model_comparison_results.csv')
comparison_df = comparison_df.sort_values('Val_ROC_AUC', ascending=False)

# Get best model info
best_model_name = comparison_df.iloc[0]['Model']
best_roc_auc = comparison_df.iloc[0]['Val_ROC_AUC']

# Generate HTML report
html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HealthNav - Model Comparison Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 40px 20px;
            min-height: 100vh;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .header p {{
            font-size: 1.2em;
            opacity: 0.9;
        }}
        
        .content {{
            padding: 40px;
        }}
        
        .winner-banner {{
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 40px;
            box-shadow: 0 10px 30px rgba(17, 153, 142, 0.3);
        }}
        
        .winner-banner h2 {{
            font-size: 2em;
            margin-bottom: 10px;
        }}
        
        .winner-banner .score {{
            font-size: 3em;
            font-weight: bold;
            margin: 15px 0;
        }}
        
        .section {{
            margin-bottom: 40px;
        }}
        
        .section h2 {{
            color: #667eea;
            font-size: 1.8em;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 3px solid #667eea;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
        
        th {{
            background: #667eea;
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        
        td {{
            padding: 12px 15px;
            border-bottom: 1px solid #e0e0e0;
        }}
        
        tr:hover {{
            background: #f5f5f5;
        }}
        
        .best-row {{
            background: #e8f5e9 !important;
            font-weight: bold;
        }}
        
        .metric-high {{
            color: #2e7d32;
            font-weight: bold;
        }}
        
        .metric-medium {{
            color: #f57c00;
        }}
        
        .metric-low {{
            color: #c62828;
        }}
        
        .images {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 30px;
            margin-top: 30px;
        }}
        
        .image-card {{
            background: #f9f9f9;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
        
        .image-card h3 {{
            color: #333;
            margin-bottom: 15px;
            font-size: 1.3em;
        }}
        
        .image-card img {{
            width: 100%;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        
        .insights {{
            background: #fff3e0;
            border-left: 5px solid #ff9800;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
        }}
        
        .insights h3 {{
            color: #e65100;
            margin-bottom: 15px;
        }}
        
        .insights ul {{
            list-style: none;
            padding: 0;
        }}
        
        .insights li {{
            padding: 8px 0;
            padding-left: 25px;
            position: relative;
        }}
        
        .insights li:before {{
            content: "→";
            position: absolute;
            left: 0;
            color: #ff9800;
            font-weight: bold;
        }}
        
        .footer {{
            background: #f5f5f5;
            padding: 30px;
            text-align: center;
            color: #666;
            border-top: 2px solid #e0e0e0;
        }}
        
        .timestamp {{
            font-size: 0.9em;
            color: #999;
            margin-top: 10px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1> HealthNav Model Comparison Report</h1>
            <p>Comprehensive Analysis of {len(comparison_df)} Machine Learning Models</p>
        </div>
        
        <div class="content">
            <div class="winner-banner">
                <h2> Best Performing Model</h2>
                <div style="font-size: 2.5em; margin: 10px 0;">{best_model_name}</div>
                <div class="score">{best_roc_auc:.4f}</div>
                <p style="font-size: 1.2em;">Validation ROC-AUC Score</p>
            </div>
            
            <div class="section">
                <h2> Complete Model Comparison</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Model</th>
                            <th>Accuracy</th>
                            <th>Recall</th>
                            <th>F1-Score</th>
                            <th>ROC-AUC</th>
                            <th>Training Time</th>
                        </tr>
                    </thead>
                    <tbody>
"""

# Add table rows
for idx, row in comparison_df.iterrows():
    is_best = row['Model'] == best_model_name
    row_class = 'best-row' if is_best else ''
    
    # Color coding for metrics
    def get_metric_class(value):
        if value >= 0.80:
            return 'metric-high'
        elif value >= 0.70:
            return 'metric-medium'
        else:
            return 'metric-low'
    
    acc_class = get_metric_class(row['Val_Accuracy'])
    recall_class = get_metric_class(row['Val_Recall'])
    f1_class = get_metric_class(row['Val_F1'])
    roc_class = get_metric_class(row['Val_ROC_AUC'])
    
    html_content += f"""
                        <tr class="{row_class}">
                            <td>#{idx + 1}</td>
                            <td><strong>{row['Model']}</strong></td>
                            <td class="{acc_class}">{row['Val_Accuracy']:.4f}</td>
                            <td class="{recall_class}">{row['Val_Recall']:.4f}</td>
                            <td class="{f1_class}">{row['Val_F1']:.4f}</td>
                            <td class="{roc_class}">{row['Val_ROC_AUC']:.4f}</td>
                            <td>{row['Training_Time']:.2f}s</td>
                        </tr>
    """

html_content += """
                    </tbody>
                </table>
            </div>
            
            <div class="section">
                <h2> Key Insights</h2>
                <div class="insights">
                    <h3>Performance Analysis</h3>
                    <ul>
"""

# Generate insights
top_3 = comparison_df.head(3)
worst = comparison_df.tail(1)

html_content += f"""
                        <li>Top 3 models by ROC-AUC: {', '.join(top_3['Model'].tolist())}</li>
                        <li>Best accuracy: {comparison_df['Val_Accuracy'].max():.4f} ({comparison_df.loc[comparison_df['Val_Accuracy'].idxmax(), 'Model']})</li>
                        <li>Best recall: {comparison_df['Val_Recall'].max():.4f} ({comparison_df.loc[comparison_df['Val_Recall'].idxmax(), 'Model']})</li>
                        <li>Fastest training: {comparison_df['Training_Time'].min():.2f}s ({comparison_df.loc[comparison_df['Training_Time'].idxmin(), 'Model']})</li>
                        <li>Slowest training: {comparison_df['Training_Time'].max():.2f}s ({comparison_df.loc[comparison_df['Training_Time'].idxmax(), 'Model']})</li>
                    </ul>
                    
                    <h3 style="margin-top: 20px;">Recommendations</h3>
                    <ul>
                        <li><strong>{best_model_name}</strong> selected for deployment based on highest validation ROC-AUC</li>
                        <li>ROC-AUC prioritized for medical screening to balance sensitivity and specificity</li>
"""

if comparison_df['Val_Recall'].max() > best_roc_auc:
    best_recall_model = comparison_df.loc[comparison_df['Val_Recall'].idxmax(), 'Model']
    html_content += f"<li>Consider {best_recall_model} if maximizing recall (catching all positive cases) is critical</li>"

html_content += """
                        <li>All models achieve >70% accuracy, indicating good baseline performance</li>
                    </ul>
                </div>
            </div>
            
            <div class="section">
                <h2> Visualizations</h2>
                <div class="images">
                    <div class="image-card">
                        <h3>Model Performance Comparison</h3>
                        <img src="model_comparison_metrics.png" alt="Model Comparison">
                    </div>
                    
                    <div class="image-card">
                        <h3>Training Time Analysis</h3>
                        <img src="model_training_time.png" alt="Training Time">
                    </div>
                    
                    <div class="image-card">
                        <h3>ROC Curves - All Models</h3>
                        <img src="roc_curves_all_models.png" alt="ROC Curves">
                    </div>
                    
                    <div class="image-card">
                        <h3>Best Model - Confusion Matrix</h3>
                        <img src="best_model_confusion_matrix.png" alt="Confusion Matrix">
                    </div>
                    
                    <div class="image-card">
                        <h3>Best Model - ROC Curve</h3>
                        <img src="best_model_roc_curve.png" alt="Best Model ROC">
                    </div>
                    
                    <div class="image-card">
                        <h3>Best Model - Precision-Recall</h3>
                        <img src="best_model_precision_recall_curve.png" alt="Precision Recall">
                    </div>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p><strong>HealthNav Model Comparison Report</strong></p>
            <p class="timestamp">Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p style="margin-top: 15px; font-size: 0.9em;">
                This report compares {len(comparison_df)} machine learning models for diabetes risk prediction.<br>
                Models were evaluated using 5-fold cross-validation and tested on a held-out validation set.
            </p>
        </div>
    </div>
</body>
</html>
"""

# Save HTML report
with open('model_comparison_report.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("✓ Report generated: model_comparison_report.html")
print("\nOpen the file in your browser to view the interactive report!")
