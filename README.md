# Credit Card Approval Prediction System

A machine learning-based classification system that predicts applicant credit risk (Low Risk vs. High Risk) using demographic, employment, and income details. It compares four algorithms (Logistic Regression, Decision Tree, Random Forest, and XGBoost) and deploys the winning classifier pipeline via a secure Flask web portal.

## Python Version Requirement
- Python 3.8+ (Tested on Python 3.12)

## Folder Structure Explanation
```
credit-card-approval-prediction/
│
├── app.py                  # Flask Application Server
├── requirements.txt        # Server Dependencies
├── README.md               # Setup Guide
│
├── data/                   # Raw Dataset Files
│   ├── application_record.csv
│   └── credit_record.csv
│
├── src/                    # Data Science Source Files
│   ├── preprocessing.py    # Target Engineering & scikit-learn preprocessing pipeline
│   └── train_model.py      # Pipelines comparison, plotting, and model saving
│
├── models/                 # Serialized Models
│   └── best_model.joblib   # Exported winning pipeline + metadata package
│
├── outputs/                # Evaluation Exports
│   ├── model_comparison.csv
│   └── plots/              # Target distribution, heatmaps, and feature charts
│
├── templates/              # HTML screens
│   ├── index.html, predict.html, result.html, batch.html
│
└── static/                 # Browser Assets
    ├── css/style.css       # Premium Banking Theme Stylesheet
    └── js/script.js        # Form validation and dynamic UI control script
```

## Setup & Environment Installation

1. Navigate to the project directory:
   ```bash
   cd /home/achyuth/SMARTBRIDGE/credit-card-approval-prediction
   ```

2. Initialize virtual environment:
   ```bash
   python3 -m venv venv
   ```

3. Activate virtual environment:
   - On Linux/macOS:
     ```bash
     source venv/bin/activate
     ```
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Location
Place the public Kaggle Credit Card Approval Prediction records manually in the `data/` directory:
- `data/application_record.csv` (Applicant profiles)
- `data/credit_record.csv` (Applicant monthly payment history)

*(Note: If raw datasets are missing, they will be downloaded automatically during training setup if net access is enabled).*

## Model Training Command
To perform target-label engineering, generate charts, compare classifier pipelines, and save the best model:
```bash
python src/train_model.py
```

## Flask Run Command
To start the local prediction web portal:
```bash
python app.py
```

## Local Application Address
Once running, open your web browser and navigate to:
- **http://127.0.0.1:5000**
