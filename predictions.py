import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
import joblib
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List


class EnergyPredictor:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.model = None

    def prepare_data(self, days_back=90):
        """
        Prepare training data from database
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        # Get historical data
        usage_data = self.db_manager.get_usage_by_date_range(start_date, end_date)

        # Convert to DataFrame
        df = pd.DataFrame(
            [
                {
                    "timestamp": record.timestamp,
                    "consumption_kwh": record.consumption_kwh,
                    "device_type": record.device_type,
                    "hour": record.timestamp.hour,
                    "day_of_week": record.timestamp.weekday(),
                    "month": record.timestamp.month,
                }
                for record in usage_data
            ]
        )

        return df

    def train_prophet_model(self):
        """
        Train time-series forecasting model using Prophet
        """
        df = self.prepare_data()

        # Aggregate by day
        daily_df = (
            df.groupby(df["timestamp"].dt.date)["consumption_kwh"].sum().reset_index()
        )
        daily_df.columns = ["ds", "y"]
        daily_df["ds"] = pd.to_datetime(daily_df["ds"])

        # Train Prophet model
        model = Prophet(
            yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False
        )
        model.fit(daily_df)

        self.model = model
        return model

    def predict_next_week(self):
        """
        Predict energy usage for next 7 days
        """
        if self.model is None:
            self.train_prophet_model()

        # Create future dataframe
        future = self.model.make_future_dataframe(periods=7)
        forecast = self.model.predict(future)

        # Return predictions
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(7)

    def train_ml_model(self):
        """
        Train ML model for hourly predictions with features
        """
        df = self.prepare_data()

        # Feature engineering
        features = ["hour", "day_of_week", "month"]
        X = df[features]
        y = df["consumption_kwh"]

        # Train Random Forest
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)

        # Save model
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/energy_predictor.pkl")

        return model

    def predict_hourly_usage(self, target_date):
        """
        Predict usage for each hour of a specific day
        """
        if not os.path.exists("models/energy_predictor.pkl"):
            print("Model not found, training new model...")
            self.train_ml_model()
        
        model = joblib.load("models/energy_predictor.pkl")

        predictions = []
        for hour in range(24):
            features = pd.DataFrame(
                {
                    "hour": [hour],
                    "day_of_week": [target_date.weekday()],
                    "month": [target_date.month],
                }
            )
            pred = model.predict(features)[0]
            predictions.append({"hour": hour, "predicted_kwh": round(pred, 2)})

        return predictions
