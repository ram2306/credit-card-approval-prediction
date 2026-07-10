import os
import urllib.request
import sys

# Ensure data directory exists
os.makedirs("/home/achyuth/SMARTBRIDGE/credit-card-approval-prediction/data", exist_ok=True)

# List of source configurations (each contains URLs for both files)
sources = [
    {
        "name": "semasuka-main",
        "app": "https://raw.githubusercontent.com/semasuka/Credit-card-approval-prediction-classification/main/datasets/application_record.csv",
        "credit": "https://raw.githubusercontent.com/semasuka/Credit-card-approval-prediction-classification/main/datasets/credit_record.csv"
    },
    {
        "name": "semasuka-master",
        "app": "https://raw.githubusercontent.com/semasuka/Credit-card-approval-prediction-classification/master/datasets/application_record.csv",
        "credit": "https://raw.githubusercontent.com/semasuka/Credit-card-approval-prediction-classification/master/datasets/credit_record.csv"
    },
    {
        "name": "gromart-master",
        "app": "https://raw.githubusercontent.com/gromart/credit-card-approval-prediction/master/data/application_record.csv",
        "credit": "https://raw.githubusercontent.com/gromart/credit-card-approval-prediction/master/data/credit_record.csv"
    },
    {
        "name": "januard29-main",
        "app": "https://raw.githubusercontent.com/januard29/Credit-Card-Approval-Prediction/main/application_record.csv",
        "credit": "https://raw.githubusercontent.com/januard29/Credit-Card-Approval-Prediction/main/credit_record.csv"
    }
]

app_dest = "/home/achyuth/SMARTBRIDGE/credit-card-approval-prediction/data/application_record.csv"
credit_dest = "/home/achyuth/SMARTBRIDGE/credit-card-approval-prediction/data/credit_record.csv"

def download_file(url, dest):
    print(f"Downloading {url} to {dest}...")
    # Add User-Agent header to avoid potential rate-limiting/blocking
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response:
        with open(dest, 'wb') as f:
            f.write(response.read())
    size_mb = os.path.getsize(dest) / (1024 * 1024)
    print(f"Downloaded successfully. Size: {size_mb:.2f} MB")

success = False
for src in sources:
    print(f"\nTrying data source: {src['name']}")
    try:
        # Download application record
        download_file(src['app'], app_dest)
        # Download credit record
        download_file(src['credit'], credit_dest)
        
        # Verify sizes are reasonable (e.g. > 1MB)
        app_size = os.path.getsize(app_dest)
        credit_size = os.path.getsize(credit_dest)
        if app_size > 500000 and credit_size > 500000:
            print(f"Source '{src['name']}' successfully validated!")
            success = True
            break
        else:
            print(f"File sizes too small (app: {app_size} bytes, credit: {credit_size} bytes). Skipping.")
            if os.path.exists(app_dest): os.remove(app_dest)
            if os.path.exists(credit_dest): os.remove(credit_dest)
    except Exception as e:
        print(f"Failed download using source '{src['name']}': {e}")
        if os.path.exists(app_dest): os.remove(app_dest)
        if os.path.exists(credit_dest): os.remove(credit_dest)

if success:
    print("\nDataset successfully acquired!")
    sys.exit(0)
else:
    print("\nERROR: Direct downloading of dataset failed on all sources.")
    print("Please place the verified Kaggle CSV files manually in the 'data/' folder:")
    print(f"  - {app_dest}")
    print(f"  - {credit_dest}")
    sys.exit(1)
