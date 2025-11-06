from sklearn.ensemble import IsolationForest
import pandas as pd
from typing import List, Dict, Any


class AnomalyDetector:
    def __init__(self):
        self.model = IsolationForest(contamination=0.1, random_state=42)

    def detect_anomalies(self, usage_data):
        """
        Detect unusual consumption patterns
        """
        df = pd.DataFrame(
            [
                {
                    "hour": r.timestamp.hour,
                    "consumption": r.consumption_kwh,
                    "device_type": r.device_type,
                }
                for r in usage_data
            ]
        )

        # One-hot encode device types
        df_encoded = pd.get_dummies(df, columns=["device_type"])

        # Check if we have enough data
        if len(df) < 10:
            return pd.DataFrame()  # Not enough data for anomaly detection
        
        # Detect anomalies
        predictions = self.model.fit_predict(df_encoded[["hour", "consumption"]])

        # Return anomalous records with original data
        df['is_anomaly'] = predictions == -1
        anomalies = df[df['is_anomaly']].copy()
        anomalies = anomalies.drop('is_anomaly', axis=1)
        
        return anomalies
