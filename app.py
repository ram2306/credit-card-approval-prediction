import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename

# Initialize flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "local-development-key")
# Path setups
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_FOLDER = PROJECT_ROOT / 'uploads'
OUTPUTS_FOLDER = PROJECT_ROOT / 'outputs'
MODEL_PATH = PROJECT_ROOT / 'models' / 'best_model.joblib'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['OUTPUTS_FOLDER'] = str(OUTPUTS_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size

# Global indicators to track model status
model_package = None
model_load_error = None

# Attempt to load model at start
try:
    if MODEL_PATH.exists():
        model_package = joblib.load(MODEL_PATH)
        print("Model loaded successfully at startup.")
    else:
        model_load_error = f"Model file not found at: {MODEL_PATH}. Please run the training script first."
        print(model_load_error)
except Exception as e:
    model_load_error = f"Failed to load model file. It may be corrupted. Error: {e}"
    print(model_load_error)

# Required features for single and batch predictions
EXPECTED_RAW_COLUMNS = [
    'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
    'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'DAYS_BIRTH', 'DAYS_EMPLOYED',
    'FLAG_WORK_PHONE', 'FLAG_PHONE', 'FLAG_EMAIL', 'OCCUPATION_TYPE',
    'CNT_FAM_MEMBERS'
]

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'csv'}

@app.route('/')
def index():
    # Show status of model load
    return render_template('index.html', model_loaded=(model_package is not None), load_error=model_load_error)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global model_package, model_load_error
    if model_package is None:
        flash(f"Service Unsuccessful: {model_load_error or 'Model not initialized.'}", 'danger')
        return redirect(url_for('index'))
        
    if request.method == 'GET':
        return render_template('predict.html')
        
    # POST - parse form data
    try:
        # 1. Fetch values and validate presence
        gender = request.form.get('gender')
        own_car = request.form.get('own_car')
        own_realty = request.form.get('own_realty')
        children_str = request.form.get('children')
        income_str = request.form.get('income')
        income_type = request.form.get('income_type')
        education = request.form.get('education')
        family_status = request.form.get('family_status')
        housing_type = request.form.get('housing_type')
        age_str = request.form.get('age')
        employment_status = request.form.get('employment_status')
        employment_years_str = request.form.get('employment_years', '0')
        occupation = request.form.get('occupation')
        work_phone_str = request.form.get('work_phone', '0')
        phone_str = request.form.get('phone', '0')
        email_str = request.form.get('email', '0')
        fam_size_str = request.form.get('fam_size')
        
        # Check required fields
        required_fields = {
            'Gender': gender, 'Own Car': own_car, 'Own Property': own_realty,
            'Children Count': children_str, 'Annual Income': income_str,
            'Income Type': income_type, 'Education': education,
            'Family Status': family_status, 'Housing Type': housing_type,
            'Age': age_str, 'Employment Status': employment_status,
            'Family Size': fam_size_str
        }
        
        for field_name, value in required_fields.items():
            if not value or str(value).strip() == '':
                raise ValueError(f"Missing required field: '{field_name}'")
                
        # 2. String to Numeric Conversions & boundary checks
        try:
            cnt_children = int(children_str)
            if cnt_children < 0:
                raise ValueError("Children count cannot be negative.")
        except ValueError as e:
            raise ValueError(f"Invalid Children Count: {e if 'negative' in str(e) else 'must be an integer'}")
            
        try:
            amt_income = float(income_str)
            if amt_income <= 0:
                raise ValueError("Total income must be positive.")
        except ValueError as e:
            raise ValueError(f"Invalid Income: {e if 'positive' in str(e) else 'must be a decimal number'}")
            
        try:
            age_years = float(age_str)
            if age_years < 18 or age_years > 100:
                raise ValueError("Age must be between 18 and 100.")
        except ValueError as e:
            raise ValueError(f"Invalid Age: {e if 'between' in str(e) else 'must be a number'}")
            
        try:
            fam_size = float(fam_size_str)
            if fam_size < 1:
                raise ValueError("Family members size must be at least 1.")
        except ValueError as e:
            raise ValueError(f"Invalid Family Size: {e if 'at least' in str(e) else 'must be an integer'}")
            
        # Parse telephone and email flags
        work_phone = int(work_phone_str)
        phone = int(phone_str)
        email = int(email_str)
        
        # Occupation type conversion (empty or Other maps to None/nan)
        if not occupation or occupation == 'Other':
            occupation_val = np.nan
        else:
            occupation_val = occupation
            
        # 3. Target conversions (Engineered variables from User Input back to DAYS)
        # Age -> DAYS_BIRTH = -Age * 365.25
        days_birth = -int(age_years * 365.25)
        
        # Employment duration -> DAYS_EMPLOYED
        if employment_status == 'Unemployed':
            days_employed = 365243
        else:
            try:
                emp_years = float(employment_years_str)
                if emp_years < 0:
                    raise ValueError("Employment duration cannot be negative.")
                if emp_years > (age_years - 14): # Assume child labor laws
                    raise ValueError("Employment duration exceeds maximum possible working duration.")
                days_employed = -int(emp_years * 365.25)
            except ValueError as e:
                raise ValueError(f"Invalid Employment Years: {e}")
                
        # 4. Construct Dataframe matching EXACT schema
        raw_df = pd.DataFrame([{
            'ID': 9999999, # Dummy ID replaced: dropped internally in pipeline
            'CODE_GENDER': gender,
            'FLAG_OWN_CAR': own_car,
            'FLAG_OWN_REALTY': own_realty,
            'CNT_CHILDREN': cnt_children,
            'AMT_INCOME_TOTAL': amt_income,
            'NAME_INCOME_TYPE': income_type,
            'NAME_EDUCATION_TYPE': education,
            'NAME_FAMILY_STATUS': family_status,
            'NAME_HOUSING_TYPE': housing_type,
            'DAYS_BIRTH': days_birth,
            'DAYS_EMPLOYED': days_employed,
            'FLAG_MOBIL': 1,
            'FLAG_WORK_PHONE': work_phone,
            'FLAG_PHONE': phone,
            'FLAG_EMAIL': email,
            'OCCUPATION_TYPE': occupation_val,
            'CNT_FAM_MEMBERS': fam_size
        }])
        
        # Ensure order matches expectations
        pipeline = model_package['pipeline']
        
        # Execute prediction
        result_class = pipeline.predict(raw_df)[0] # 0 or 1
        
        # Extract proba explicitly
        prob_approval = None
        prob_rejection = None
        if hasattr(pipeline, 'predict_proba'):
            probas = pipeline.predict_proba(raw_df)[0]
            # probas[0] = probability of Low Risk (0), probas[1] = probability of High Risk (1)
            prob_approval = float(probas[0]) * 100
            prob_rejection = float(probas[1]) * 100
            
        prediction_meta = {
            'predicted_class': int(result_class),
            'prob_approval': prob_approval,
            'prob_rejection': prob_rejection,
            'model_name': model_package['metadata']['selected_model_name']
        }
        
        # Map values for display in results
        input_summary = {
            'Gender': 'Male' if gender == 'M' else 'Female',
            'Car Ownership': 'Yes' if own_car == 'Y' else 'No',
            'Realty Ownership': 'Yes' if own_realty == 'Y' else 'No',
            'Children Count': cnt_children,
            'Annual Income': f"${amt_income:,.2f}",
            'Education': education,
            'Employment Status': 'Unemployed' if employment_status == 'Unemployed' else f"Employed ({emp_years:.1f} years)",
            'Age': f"{int(age_years)} years"
        }
        
        return render_template('result.html', pred=prediction_meta, inputs=input_summary)
        
    except Exception as e:
        flash(f"Form submission error: {e}", 'danger')
        return render_template('predict.html', form_data=request.form)

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    global model_package, model_load_error
    if model_package is None:
        flash(f"Service Unsuccessful: {model_load_error or 'Model not initialized.'}", 'danger')
        return redirect(url_for('index'))
        
    if request.method == 'GET':
        return render_template('batch.html')
        
    # Check if files parameter is in post request
    if 'file' not in request.files:
        flash('No file part in the request.', 'danger')
        return redirect(url_for('batch'))
        
    file = request.files['file']
    if file.filename == '':
        flash('No CSV file selected to upload.', 'danger')
        return redirect(url_for('batch'))
        
    if not allowed_file(file.filename):
        flash('Invalid file format. Upload must be a CSV file.', 'danger')
        return redirect(url_for('batch'))
        
    try:
        # Save file securely
        filename = secure_filename(file.filename)
        # Add timestamp prefix to avoid filename collisions
        ts_filename = f"batch_{int(pd.Timestamp.now().timestamp())}_{filename}"
        upload_path = UPLOAD_FOLDER / ts_filename
        file.save(str(upload_path))
        
        # 1. Read CSV safely
        try:
            batch_df = pd.read_csv(upload_path)
        except Exception as csv_err:
            raise ValueError(f"Unable to parse CSV file: {csv_err}")
            
        if batch_df.empty:
            raise ValueError("Uploaded CSV file is empty.")
            
        # 2. Check for required features schema
        # Note: We check columns required by features. If ID is missing, we populate it
        missing_columns = []
        for col in EXPECTED_RAW_COLUMNS:
            if col not in batch_df.columns:
                # ID and FLAG_MOBIL can be filled automatically if needed, 
                # but let's check for standard feature columns
                if col == 'ID':
                    batch_df['ID'] = range(1000000, 1000000 + len(batch_df))
                elif col == 'FLAG_MOBIL':
                    batch_df['FLAG_MOBIL'] = 1
                else:
                    missing_columns.append(col)
                    
        if missing_columns:
            raise ValueError(f"Uploaded CSV is missing these required record columns: {missing_columns}")
            
        # 3. Execute batch prediction
        pipeline = model_package['pipeline']
        
        print(f"Running predictions on batch file of shape: {batch_df.shape}")
        
        # Predict target class
        batch_df['Predicted_Class'] = pipeline.predict(batch_df)
        
        # Predict target probs - map P(class 0) as Approval probability
        if hasattr(pipeline, 'predict_proba'):
            probas = pipeline.predict_proba(batch_df)
            # probas[:, 0] is the probability of class 0 (Low Risk / Approval Likely)
            batch_df['Approval_Probability_%'] = (probas[:, 0] * 100).round(2)
            batch_df['Rejection_Probability_%'] = (probas[:, 1] * 100).round(2)
        else:
            batch_df['Approval_Probability_%'] = np.nan
            
        # Map class codes to text labels
        class_mapping = {
            0: 'Low Risk / Approval Likely',
            1: 'High Risk / Rejection Likely'
        }
        batch_df['Eligibility_Estimate'] = batch_df['Predicted_Class'].map(class_mapping)
        
        # 4. Save structured output CSV
        output_filename = f"predicted_{ts_filename}"
        output_path = OUTPUTS_FOLDER / output_filename
        batch_df.to_csv(output_path, index=False)
        
        # Output summary counts
        counts = batch_df['Predicted_Class'].value_counts().to_dict()
        approved_count = counts.get(0, 0)
        rejected_count = counts.get(1, 0)
        total_count = len(batch_df)
        
        summary = {
            'total': total_count,
            'approved': approved_count,
            'rejected': rejected_count,
            'approved_pct': round((approved_count / total_count) * 100, 2),
            'download_file': output_filename
        }
        
        flash("Batch prediction completed successfully!", "success")
        return render_template('batch.html', summary=summary)
        
    except Exception as e:
        print(f"Batch processing error: {e}")
        flash(f"Batch processing failed: {e}", 'danger')
        return redirect(url_for('batch'))

@app.route('/download/<filename>')
def download_file_route(filename):
    outputs_path = str(OUTPUTS_FOLDER)
    if os.path.exists(os.path.join(outputs_path, filename)):
        return send_from_directory(outputs_path, filename, as_attachment=True)
    else:
        flash("Requested file does not exist or has been deleted.", "danger")
        return redirect(url_for('batch'))

if __name__ == '__main__':
    app.run(debug=True)
