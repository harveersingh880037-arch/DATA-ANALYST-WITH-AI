"""
FILE: agents/automl_agent.py
PURPOSE: Automated Machine Learning (AutoML) Agent
ENHANCED: Automatically detects task (classification vs regression), encodes features, 
          trains multiple models, and returns the best performing one.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, f1_score

# Models
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
try:
    from xgboost import XGBRegressor, XGBClassifier
except ImportError:
    XGBRegressor = None
    XGBClassifier = None


class AutoMLAgent:

    @staticmethod
    def detect_task(df, target_col):
        """Determines if the task is Regression or Classification."""
        if pd.api.types.is_numeric_dtype(df[target_col]):
            unique_vals = df[target_col].nunique()
            if unique_vals <= 15:
                return "Classification"  # Few unique numeric values -> likely classes
            return "Regression"
        return "Classification"

    @staticmethod
    def run_automl(df, target_col, test_size=0.2):
        """
        Runs an automated pipeline:
        1. Preprocessing (missing values, encoding, scaling)
        2. Detect Task
        3. Train models
        4. Return best model and metrics
        """
        try:
            # Drop target missing values
            df = df.dropna(subset=[target_col]).copy()
            
            # Detect task
            task_type = AutoMLAgent.detect_task(df, target_col)
            
            # Separate Features and Target
            X = df.drop(columns=[target_col])
            y = df[target_col]

            # Preprocess X
            numeric_cols = X.select_dtypes(include=['number']).columns
            categorical_cols = X.select_dtypes(exclude=['number']).columns

            # Fill missing
            for col in numeric_cols:
                X[col] = X[col].fillna(X[col].median())
            for col in categorical_cols:
                X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else "Unknown")

            # Encode categorical
            label_encoders = {}
            for col in categorical_cols:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                label_encoders[col] = le

            # Encode target if classification
            target_le = None
            if task_type == "Classification" and not pd.api.types.is_numeric_dtype(y):
                target_le = LabelEncoder()
                y = target_le.fit_transform(y.astype(str))

            # Train/Test Split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

            # Scale
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            results = []
            best_model = None
            best_score = -np.inf
            best_model_name = ""

            if task_type == "Regression":
                models = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest Regressor": RandomForestRegressor(n_estimators=50, random_state=42)
                }
                if XGBRegressor:
                    models["XGBoost Regressor"] = XGBRegressor(n_estimators=50, random_state=42)

                for name, model in models.items():
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    r2 = r2_score(y_test, preds)
                    mse = mean_squared_error(y_test, preds)
                    results.append({"Model": name, "R² Score": round(r2, 4), "MSE": round(mse, 4)})
                    
                    if r2 > best_score:
                        best_score = r2
                        best_model = model
                        best_model_name = name

            else:  # Classification
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=500),
                    "Random Forest Classifier": RandomForestClassifier(n_estimators=50, random_state=42)
                }
                if XGBClassifier:
                    models["XGBoost Classifier"] = XGBClassifier(n_estimators=50, random_state=42, use_label_encoder=False, eval_metric='logloss')

                for name, model in models.items():
                    model.fit(X_train, y_train)
                    preds = model.predict(X_test)
                    acc = accuracy_score(y_test, preds)
                    # Check unique classes in target to decide F1 average method
                    f1_avg = 'binary' if len(np.unique(y)) == 2 else 'weighted'
                    f1 = f1_score(y_test, preds, average=f1_avg)
                    results.append({"Model": name, "Accuracy": round(acc, 4), "F1 Score": round(f1, 4)})
                    
                    if acc > best_score:
                        best_score = acc
                        best_model = model
                        best_model_name = name

            results_df = pd.DataFrame(results)
            
            return {
                "status": "success",
                "task_type": task_type,
                "best_model_name": best_model_name,
                "best_score": round(best_score, 4),
                "results_df": results_df
            }

        except Exception as e:
            return {"status": "error", "message": str(e)}
