import os
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Define class for feature engineering to be serialized in the final pipeline
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-Learn transformer to perform feature engineering on raw applicant data.
    Converts DAYS_BIRTH to Age in years, DAYS_EMPLOYED to Years_Employed (handling the 
    365243 unemployed sentinel correctly), and drops target leaking/constant columns (ID, FLAG_MOBIL).
    """
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        # Keep features dataframe modification safe from SettingWithCopyWarnings
        X_out = X.copy()
        
        # 1. Convert DAYS_BIRTH to Age in years (positive float)
        if 'DAYS_BIRTH' in X_out.columns:
            X_out['Age'] = -X_out['DAYS_BIRTH'] / 365.25
        else:
            X_out['Age'] = 30.0 # fallback
            
        # 2. Convert DAYS_EMPLOYED to Years_Employed & FLAG_UNEMPLOYED
        if 'DAYS_EMPLOYED' in X_out.columns:
            # Special sentinel 365243 indicates unemployed applicant
            is_unemployed = X_out['DAYS_EMPLOYED'] >= 365243
            X_out['FLAG_UNEMPLOYED'] = is_unemployed.astype(int)
            X_out['Years_Employed'] = X_out['DAYS_EMPLOYED'].apply(
                lambda x: 0.0 if x >= 365243 else -x / 365.25
            )
        else:
            X_out['FLAG_UNEMPLOYED'] = 0
            X_out['Years_Employed'] = 0.0
            
        # 3. Clean up the columns (dropping ID, DAYS_BIRTH, DAYS_EMPLOYED, and zero-variance FLAG_MOBIL)
        cols_to_drop = ['ID', 'DAYS_BIRTH', 'DAYS_EMPLOYED', 'FLAG_MOBIL']
        for col in cols_to_drop:
            if col in X_out.columns:
                X_out = X_out.drop(columns=[col])
                
        return X_out

def load_and_engineer_target(data_dir):
    """
    Loads raw CSV data, filters duplicate/invalid records, performs target engineering,
    merges features with target risk class, and returns the combined pandas DataFrame.
    """
    app_path = os.path.join(data_dir, 'application_record.csv')
    credit_path = os.path.join(data_dir, 'credit_record.csv')
    
    if not os.path.exists(app_path) or not os.path.exists(credit_path):
        raise FileNotFoundError(
            f"Dataset files not found in {data_dir}. Ensure 'application_record.csv' "
            f"and 'credit_record.csv' are placed correctly."
        )
        
    app_df = pd.read_csv(app_path)
    credit_df = pd.read_csv(credit_path)
    
    if app_df.empty or credit_df.empty:
        raise ValueError("One or both datasets are empty.")

    # 1. Target Engineering in credit_record
    # STATUS values:
    # 0: 1-29 days overdue, 1: 30-59 days overdue, 2: 60-89 days overdue, 
    # 3: 90-119 days overdue, 4: 120-149 days overdue, 5: 150+ days overdue (bad debt/write-offs)
    # C: Paid off, X: No loan
    #
    # We define:
    # 1 = High Risk / Rejection Likely (Applicants who have ever had overdue status '1', '2', '3', '4', '5' / 30+ days overdue)
    # 0 = Low Risk / Approval Likely  (Applicants with only '0', 'C', or 'X' status histories / always under 30 days overdue)
    
    high_risk_status = {'1', '2', '3', '4', '5'}
    
    # Filter credit dataframe to find IDs that ever had a high risk status
    high_risk_ids = set(credit_df[credit_df['STATUS'].isin(high_risk_status)]['ID'].unique())
    
    target_df = pd.DataFrame({'ID': credit_df['ID'].unique()})
    target_df['target'] = target_df['ID'].apply(lambda x: 1 if x in high_risk_ids else 0)
    
    # 2. Preprocess & Deduplicate applicant records
    # Remove duplicate ID rows that contain conflicting demographic profiles (data errors)
    dup_ids = app_df[app_df.duplicated(subset=['ID'], keep=False)]['ID'].unique()
    app_cleaned = app_df[~app_df['ID'].isin(dup_ids)].copy()
    
    # Drop features-only duplicates where demographics are identical (excluding ID) to prevent redundancy
    feature_cols = [c for c in app_cleaned.columns if c != 'ID']
    app_cleaned = app_cleaned.drop_duplicates(subset=feature_cols, keep='first')
    
    # 3. Merge features and target
    # Use inner join to only keep instances containing both demographic profiles and credit behaviors
    df_merged = pd.merge(app_cleaned, target_df, on='ID', how='inner')
    
    return df_merged

def create_preprocessing_pipeline():
    """
    Creates and returns a scikit-learn preprocessing ColumnTransformer pipeline.
    Expects input dataframe to have been run through FeatureEngineer first.
    """
    numeric_features = ['CNT_CHILDREN', 'AMT_INCOME_TOTAL', 'Age', 'Years_Employed', 'CNT_FAM_MEMBERS']
    categorical_features = [
        'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 
        'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE'
    ]
    binary_features = ['FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL', 'FLAG_UNEMPLOYED']
    
    # Numerical Preprocessing: impute missing with median, scale features
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical Preprocessing: fill missing with 'Unknown', one-hot encode ignoring unknowns during inference
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Binary/Ordinal attributes: check missing, pass through
    binary_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])
    
    # Bundle preprocessors
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('bin', binary_transformer, binary_features)
        ],
        remainder='drop'
    )
    
    return preprocessor
