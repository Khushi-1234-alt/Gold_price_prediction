# app.py (cleaned, corrected, ready-to-run)
from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import json
import joblib
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb

app = Flask(__name__)
app.secret_key = "your_secret_key_here"

# Paths
MODEL_PKL = "gold_price_model.pkl"
RESULTS_JSON = "results.json"
UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Simple user store
users = {"admin": "password123"}

# Helpers
def save_results(results_dict):
    with open(RESULTS_JSON, "w") as f:
        json.dump(results_dict, f)

def load_results():
    if not os.path.exists(RESULTS_JSON):
        return None
    with open(RESULTS_JSON, "r") as f:
        return json.load(f)

def save_model_bundle(model, scaler, imputer, feature_columns):
    bundle = {"model": model, "scaler": scaler, "imputer": imputer, "features": feature_columns}
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(bundle, f)

def load_model_bundle():
    if not os.path.exists(MODEL_PKL):
        return None
    with open(MODEL_PKL, "rb") as f:
        return pickle.load(f)

def numeric_feature_dataframe(df):
    """Return DataFrame with only numeric columns (int/float)."""
    return df.select_dtypes(include=["int64", "float64", "float32", "int32"])

# -----------------------
# AUTH
# -----------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if users.get(username) == password:
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        flash("Invalid username or password", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out.", "info")
    return redirect(url_for("login"))

def login_required(f):
    from functools import wraps
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            flash("Please login first!", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper

# -----------------------
# PAGES
# -----------------------
@app.route("/")
@login_required
def index():
    return render_template("index.html")

@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    preview_html = None
    if request.method == "POST":
        file = request.files.get("csv_file") or request.files.get("file")
        if not file:
            flash("No file provided.", "danger")
            return redirect(url_for("upload"))
        if not file.filename.endswith(".csv"):
            flash("Please upload a CSV file.", "danger")
            return redirect(url_for("upload"))
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        session["uploaded_data"] = filepath
        try:
            df = pd.read_csv(filepath)
            preview_html = df.head(10).to_html(classes="table table-striped", index=False)
            flash("File uploaded and preview generated.", "success")
        except Exception as e:
            flash(f"File saved but failed to read CSV: {e}", "warning")
    return render_template("upload.html", preview_data=preview_html)

# -----------------------
# TRAIN
# -----------------------
# Expose both endpoints train and train_models to avoid template mismatch
@app.route("/train", methods=["GET", "POST"])
@app.route("/train_models", methods=["GET", "POST"])
@login_required
def train():
    """
    Train multiple models and save the best model.
    Saves:
     - results.json : dict of {model_name: {"rmse":..., "r2":...}}
     - gold_price_model.pkl : pickle bundle with best model + scaler + imputer + features
    """
    if request.method == "GET":
        # render page (train button available)
        results = load_results()
        return render_template("train.html", results=results)

    # POST -> run training
    if "uploaded_data" not in session:
        flash("Please upload a dataset first.", "warning")
        return redirect(url_for("upload"))

    filepath = session["uploaded_data"]
    if not os.path.exists(filepath):
        flash("Uploaded file not found on disk. Re-upload please.", "danger")
        return redirect(url_for("upload"))

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        flash(f"Failed to read uploaded CSV: {e}", "danger")
        return redirect(url_for("upload"))

    # Target detection: prefer GLD then Price else ask user
    target_candidates = ["GLD", "Price", "gld", "price"]
    target_col = None
    for t in target_candidates:
        if t in df.columns:
            target_col = t
            break
    if target_col is None:
        flash("Target column not found. Make sure CSV has 'GLD' or 'Price' column.", "danger")
        return redirect(url_for("upload"))

    # Drop rows where target is NaN
    df = df.dropna(subset=[target_col]).copy()
    if df.shape[0] < 10:
        flash("Not enough rows with a valid target to train.", "danger")
        return redirect(url_for("upload"))

    # Keep only numeric features
    X_df = numeric_feature_dataframe(df.drop(columns=[target_col], errors="ignore"))
    y = df[target_col]

    if X_df.shape[1] == 0:
        flash("No numeric features found to train on.", "danger")
        return redirect(url_for("upload"))

    # Impute & scale
    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(X_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Define models
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": xgb.XGBRegressor(eval_metric="rmse", random_state=42, n_estimators=100)
    }

    results_dict = {}
    best_rmse = float("inf")
    best_model_name = None
    best_model_obj = None

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mse = mean_squared_error(y_test, preds)
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, preds))

            results_dict[name] = {"rmse": round(rmse, 6), "r2": round(r2, 6)}
            if rmse < best_rmse:
                best_rmse = rmse
                best_model_name = name
                best_model_obj = model
        except Exception as e:
            results_dict[name] = {"error": str(e)}

    # Save results to JSON for dashboard
    save_results(results_dict)

    # Save best model bundle (model, scaler, imputer, feature columns)
    feature_columns = list(X_df.columns)
    if best_model_obj is not None:
        save_model_bundle(best_model_obj, scaler, imputer, feature_columns)
        flash(f"Training completed! Best Model: {best_model_name}", "success")
    else:
        flash("Training ran but no model succeeded.", "warning")

    return redirect(url_for("dashboard"))

# -----------------------
# DASHBOARD
# -----------------------
@app.route("/dashboard")
@login_required
def dashboard():
    results = load_results()
    if not results:
        flash("Train models first!", "warning")
        return render_template("dashboard.html", results={}, selected_model=None)
    
    # Get the selected model from query parameter
    selected_model = request.args.get('model', list(results.keys())[0] if results else None)
    
    return render_template("dashboard.html", results=results, selected_model=selected_model)

# -----------------------
# PREDICT
# -----------------------
@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    prediction = None
    error = None
    # load model bundle if exists
    model_bundle = load_model_bundle()
    feature_columns = model_bundle["features"] if model_bundle else []

    if request.method == "POST":
        try:
            # Build mapping from posted form keys to float values
            form_vals = {}
            for k, v in request.form.items():
                if v is None or v == "":
                    continue
                # normalize key names to lower, replace spaces and slashes
                norm_k = k.strip().lower().replace(" ", "").replace("/", "").replace("_", "")
                form_vals[norm_k] = float(v)

            if not model_bundle:
                raise RuntimeError("No trained model found. Train a model first.")

            model = model_bundle["model"]
            scaler = model_bundle["scaler"]
            imputer = model_bundle["imputer"]
            features = model_bundle["features"]  # list of names used during training

            # Build input vector aligned to features
            x_row = []
            # If user uploaded a dataset previously, we can use last-known values for missing features
            recent_df = None
            if "uploaded_data" in session and os.path.exists(session["uploaded_data"]):
                try:
                    recent_df = pd.read_csv(session["uploaded_data"])
                except Exception:
                    recent_df = None

            for feat in features:
                norm_feat = feat.strip().lower().replace(" ", "").replace("/", "").replace("_", "")
                if norm_feat in form_vals:
                    x_row.append(form_vals[norm_feat])
                else:
                    # try to pull from recent_df last row
                    val = 0.0
                    if recent_df is not None and feat in recent_df.columns and not recent_df[feat].isnull().all():
                        # use last non-null value if available
                        last_val = recent_df[feat].dropna().values
                        if len(last_val) > 0:
                            val = float(last_val[-1])
                    x_row.append(val)

            X_new = np.array([x_row], dtype=float)
            # Impute & scale using saved objects
            X_new = imputer.transform(X_new)
            X_new = scaler.transform(X_new)
            prediction = float(model.predict(X_new)[0])
            flash(f"Predicted value: {round(prediction, 4)}", "success")
        except Exception as e:
            error = str(e)
            flash(f"Prediction failed: {error}", "danger")

    # Render predict template - template may include fields for common features
    # Provide feature list so template can render inputs dynamically if desired
    return render_template("predict.html", prediction=prediction, error=error, feature_columns=feature_columns)

## database ##
# Add at the top with other imports
from database import GoldPriceDatabase

# ---------------Upload_future_data----------------
@app.route("/upload_future_data", methods=["GET", "POST"])
@login_required
def upload_future_data():
    """Upload new data for future predictions and model updates"""
    # Get current database stats
    data_count = gold_db.get_data_count()
    latest_date = gold_db.get_latest_date()
    
    if request.method == "POST":
        file = request.files.get("csv_file")
        if file and file.filename.endswith('.csv'):
            try:
                # Read and validate new data
                new_df = pd.read_csv(file)
                
                # Check required columns
                required_cols = ['Date', 'GLD', 'SPX', 'USO', 'SLV', 'EUR/USD']
                missing_cols = [col for col in required_cols if col not in new_df.columns]
                
                if missing_cols:
                    flash(f"Missing required columns: {', '.join(missing_cols)}", "danger")
                    return render_template("upload_future_data.html", 
                                         data_count=data_count, 
                                         latest_date=latest_date)
                
                # Process and add to database
                success_count = 0
                for _, row in new_df.iterrows():
                    data_dict = {
                        'date': row['Date'],
                        'spx': row['SPX'],
                        'usd': row['USO'],
                        'slv': row['SLV'],
                        'eur': row['EUR/USD'],
                        'gld': row['GLD']
                    }
                    if gold_db.add_daily_data(data_dict):
                        success_count += 1
                
                flash(f"Successfully added {success_count} new records to database!", "success")
                
                # Retrain model if requested
                if request.form.get('retrain_model') and success_count > 0:
                    session['new_data_available'] = True
                    return redirect(url_for('retrain_model'))
                else:
                    return redirect(url_for('upload_future_data'))
                    
            except Exception as e:
                flash(f"Error processing file: {str(e)}", "danger")
        else:
            flash("Please upload a valid CSV file", "danger")
    
    return render_template("upload_future_data.html", 
                         data_count=data_count, 
                         latest_date=latest_date)

#----------------retrain_model-------------------
@app.route("/retrain_model", methods=["GET", "POST"])
@login_required
def retrain_model():
    """Retrain model with latest data including new future data"""
    # Get current database stats
    data_count = gold_db.get_data_count()
    latest_date = gold_db.get_latest_date()
    
    if request.method == "POST":
        try:
            # Get all data from database
            df = gold_db.get_all_data()
            
            if len(df) < 50:
                flash("Insufficient data for training (minimum 50 records required)", "danger")
                return redirect(url_for('upload_future_data'))
            
            # Set target column
            target_col = "gld"
            
            # Prepare features (using your existing function)
            X_df = numeric_feature_dataframe(df.drop(columns=[target_col, 'id', 'date', 'created_at'], errors="ignore"))
            y = df[target_col]
            
            if X_df.shape[1] == 0:
                flash("No numeric features found to train on.", "danger")
                return redirect(url_for('upload_future_data'))
            
            # Your existing training logic (from train() function)
            # Impute & scale
            imputer = SimpleImputer(strategy="mean")
            X_imputed = imputer.fit_transform(X_df)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imputed)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            
            # Define models
            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTree": DecisionTreeRegressor(random_state=42),
                "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
                "GradientBoosting": GradientBoostingRegressor(random_state=42),
                "XGBoost": xgb.XGBRegressor(random_state=42, n_estimators=100)
            }
            
            results_dict = {}
            best_rmse = float("inf")
            best_model_name = None
            best_model_obj = None
            
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    mse = mean_squared_error(y_test, preds)
                    rmse = float(np.sqrt(mse))
                    r2 = float(r2_score(y_test, preds))
                    
                    results_dict[name] = {"rmse": round(rmse, 6), "r2": round(r2, 6)}
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model_name = name
                        best_model_obj = model
                except Exception as e:
                    results_dict[name] = {"error": str(e)}
            
            # Save results and model
            save_results(results_dict)
            feature_columns = list(X_df.columns)
            
            if best_model_obj is not None:
                save_model_bundle(best_model_obj, scaler, imputer, feature_columns)
                
                # Archive old model
                archive_old_model()
                
                session.pop('new_data_available', None)
                flash(f"Model successfully retrained with {len(df)} records! Best Model: {best_model_name}", "success")
                return redirect(url_for('dashboard'))
            else:
                flash("Training completed but no valid model was produced", "warning")
                
        except Exception as e:
            flash(f"Retraining failed: {str(e)}", "danger")
    
    return render_template("retrain_model.html", 
                         new_data_available=session.get('new_data_available', False),
                         data_count=data_count,
                         latest_date=latest_date)
# Add these imports at the top with your other imports
from datetime import datetime, timedelta
import sqlite3
def archive_old_model():
    """Archive the previous model before saving new one"""
    if os.path.exists(MODEL_PKL):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_dir = "archived_models"
        os.makedirs(archive_dir, exist_ok=True)
        archive_path = os.path.join(archive_dir, f"model_{timestamp}.pkl")
        os.rename(MODEL_PKL, archive_path)
        print(f"Archived previous model to {archive_path}")
# -----------------initial_data-------------------------
@app.route("/import_initial_data", methods=["GET", "POST"])
@login_required
def import_initial_data():
    """One-time import of existing CSV data to database"""
    if request.method == "POST":
        file = request.files.get("csv_file")
        if file and file.filename.endswith('.csv'):
            try:
                df = pd.read_csv(file)
                success_count = 0
                
                for _, row in df.iterrows():
                    # Map your CSV columns to database format
                    data_dict = {
                        'date': row['Date'],
                        'spx': row['SPX'],
                        'usd': row['USO'], 
                        'slv': row['SLV'],
                        'eur': row['EUR/USD'],
                        'gld': row['GLD']
                    }
                    if gold_db.add_daily_data(data_dict):
                        success_count += 1
                
                flash(f"Successfully imported {success_count} records to database!", "success")
                return redirect(url_for('upload_future_data'))
                
            except Exception as e:
                flash(f"Import failed: {str(e)}", "danger")
    
    return '''
    <form method="POST" enctype="multipart/form-data">
        <h2>Import Initial Data to Database</h2>
        <input type="file" name="csv_file" accept=".csv" required>
        <button type="submit">Import</button>
    </form>
    '''

# -----------------Initialize database-----------------
gold_db = GoldPriceDatabase()

# -----------------------
# RUN
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)
