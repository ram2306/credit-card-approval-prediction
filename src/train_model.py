import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)

# Relative imports from current directory or path insertion
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.preprocessing import (
    FeatureEngineer, load_and_engineer_target, create_preprocessing_pipeline
)

def generate_eda_plots(df, plots_dir):
    """
    Generates and saves the mandatory exploratory data analysis plots.
    """
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 1. Target class distribution
    plt.figure(figsize=(6, 5))
    ax = sns.countplot(data=df, x='target', hue='target', palette=['#3b7a57', '#d9381e'], legend=False)
    plt.title('Target Class Distribution\n(0: Low Risk, 1: High Risk)', fontsize=14, fontweight='bold')
    plt.xlabel('Risk Status')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['Low Risk (0)', 'High Risk (1)'])
    # Annotate counts
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(plots_dir / 'target_distribution.png', dpi=150)
    plt.close()
    
    # 2. Annual income distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='AMT_INCOME_TOTAL', hue='target', kde=True, bins=30, palette=['#3b7a57', '#d9381e'])
    plt.title('Annual Income Distribution by Risk Target', fontsize=14, fontweight='bold')
    plt.xlabel('Annual Income (USD)')
    plt.ylabel('Density')
    plt.xlim(0, df['AMT_INCOME_TOTAL'].quantile(0.99)) # Crop outlier tail
    plt.tight_layout()
    plt.savefig(plots_dir / 'income_distribution.png', dpi=150)
    plt.close()
    
    # 3. Income type distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, y='NAME_INCOME_TYPE', hue='target', palette=['#3b7a57', '#d9381e'])
    plt.title('Income Type Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Count')
    plt.ylabel('Income Type')
    plt.tight_layout()
    plt.savefig(plots_dir / 'income_type_distribution.png', dpi=150)
    plt.close()
    
    # 4. Education level distribution
    plt.figure(figsize=(9, 5))
    sns.countplot(data=df, y='NAME_EDUCATION_TYPE', hue='target', palette=['#3b7a57', '#d9381e'])
    plt.title('Education Level Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Count')
    plt.ylabel('Education')
    plt.tight_layout()
    plt.savefig(plots_dir / 'education_distribution.png', dpi=150)
    plt.close()
    
    # 5. Family status distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, y='NAME_FAMILY_STATUS', hue='target', palette=['#3b7a57', '#d9381e'])
    plt.title('Family Status Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Count')
    plt.ylabel('Family Status')
    plt.tight_layout()
    plt.savefig(plots_dir / 'family_status_distribution.png', dpi=150)
    plt.close()
    
    # 6. Housing type distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, y='NAME_HOUSING_TYPE', hue='target', palette=['#3b7a57', '#d9381e'])
    plt.title('Housing Type Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Count')
    plt.ylabel('Housing Type')
    plt.tight_layout()
    plt.savefig(plots_dir / 'housing_distribution.png', dpi=150)
    plt.close()

    # Apply FeatureEngineer to derive Age & Years_Employed for correlation analysis
    fe = FeatureEngineer()
    temp_df = fe.transform(df)
    
    # 7. Employment duration distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(data=temp_df, x='Years_Employed', hue='target', kde=True, bins=25, palette=['#3b7a57', '#d9381e'])
    plt.title('Employment Duration Distribution (Years)', fontsize=14, fontweight='bold')
    plt.xlabel('Years Employed')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(plots_dir / 'employment_duration_distribution.png', dpi=150)
    plt.close()
    
    # 8. Numeric correlation heatmap
    plt.figure(figsize=(8, 6))
    numeric_cols = ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'Age', 'Years_Employed', 'CNT_FAM_MEMBERS', 'target']
    corr_matrix = temp_df[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.3f', linewidths=0.5)
    plt.title('Correlation Heatmap of Numeric Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(plots_dir / 'correlation_heatmap.png', dpi=150)
    plt.close()
    
    print(f"All EDA plots saved successfully to {plots_dir}")

def train_and_evaluate():
    data_dir = project_root / 'data'
    outputs_dir = project_root / 'outputs'
    models_dir = project_root / 'models'
    plots_dir = outputs_dir / 'plots'
    
    os.makedirs(outputs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Load and merge raw data
    print("Loading data and engineering target risk variable...")
    df = load_and_engineer_target(data_dir)
    print(f"Merged Dataset Shape: {df.shape}")
    
    # Generate EDA plots
    print("Generating EDA plots...")
    generate_eda_plots(df, plots_dir)
    
    # 2. Split Features & Target
    X = df.drop(columns=['target'])
    y = df['target']
    
    # Stratified Train/Test Split to retain class fractions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training features shape: {X_train.shape}, labels count: {y_train.shape[0]}")
    print(f"Testing features shape: {X_test.shape}, labels count: {y_test.shape[0]}")
    print(f"Training Class distribution:\n{y_train.value_counts(normalize=True)*100}")
    
    # Calculate scale_pos_weight dynamically from training data to feed to XGBoost
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    xgboost_scale = neg_count / pos_count
    print(f"XGBoost scale_pos_weight dynamic target weight: {xgboost_scale:.2f}")
    
    # 3. Define Preprocessing Pipeline
    preprocessor = create_preprocessing_pipeline()
    
    # 4. Initialize classifiers inside complete pipelines
    classifiers = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42
        ),
        'Decision Tree': DecisionTreeClassifier(
            class_weight='balanced', max_depth=10, random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            class_weight='balanced', n_estimators=150, max_depth=15, 
            random_state=42, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            scale_pos_weight=xgboost_scale, eval_metric='logloss',
            random_state=42, n_jobs=-1
        )
    }
    
    model_comparison_results = []
    trained_pipelines = {}
    evaluation_metrics = {}
    
    for name, clf in classifiers.items():
        print(f"\nTraining pipeline for: {name}...")
        
        # Complete Pipeline: raw input -> Feature Engineer -> Preprocessing ColumnTransformer -> Classifier
        pipeline = Pipeline([
            ('engineer', FeatureEngineer()),
            ('preprocess', preprocessor),
            ('classifier', clf)
        ])
        
        # Train Pipeline
        pipeline.fit(X_train, y_train)
        
        # Predict classes and probabilities
        y_pred = pipeline.predict(X_test)
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        else:
            auc = np.nan
            
        # Metric Calculations
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        trained_pipelines[name] = pipeline
        evaluation_metrics[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        }
        
        print(f"Results for {name}:")
        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1-Score: {f1:.4f} | ROC-AUC: {auc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Append comparison stats
        model_comparison_results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        })
        
    # Write Comparison table
    comparison_df = pd.DataFrame(model_comparison_results)
    comparison_path = outputs_dir / 'model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nModel comparison table saved to: {comparison_path}")
    
    # 5. Select Winning Pipeline
    # To address class imbalance, we prioritize F1-Score (balance between precision & recall) 
    # and high-risk Recall (our sensitivity to catching defaults).
    print("\nSelecting the best performing model pipeline based on F1-Score...")
    best_model_name = comparison_df.sort_values(by='F1-Score', ascending=False).iloc[0]['Model']
    best_pipeline = trained_pipelines[best_model_name]
    best_metrics = evaluation_metrics[best_model_name]
    print(f"Winning Model: {best_model_name} (F1-Score: {best_metrics['F1-Score']:.4f})")
    
    # 6. Save Pipeline & Metadata
    # Schema specifications
    categorical_cols = [
        'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 
        'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE'
    ]
    numeric_cols = [
        'CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'CNT_FAM_MEMBERS',
        'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL'
    ]
    raw_columns = list(X.columns)
    
    save_package = {
        'pipeline': best_pipeline,
        'metadata': {
            'selected_model_name': best_model_name,
            'expected_input_columns': raw_columns,
            'numerical_feature_names': numeric_cols,
            'categorical_feature_names': categorical_cols,
            'class_label_meanings': {
                0: 'Low Risk / Approval Likely',
                1: 'High Risk / Rejection Likely'
            },
            'evaluation_metrics': best_metrics
        }
    }
    
    model_save_path = models_dir / 'best_model.joblib'
    joblib.dump(save_package, model_save_path)
    print(f"Winning pipeline and metadata serialized to: {model_save_path}")
    
if __name__ == '__main__':
    train_and_evaluate()
