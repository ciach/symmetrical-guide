import pandas as pd
from typing import Dict, Any, List


class RecommendationEngine:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.user_profile = {}

    def build_user_profile(self):
        """
        Analyze user's energy consumption patterns
        """
        # Get recent data
        usage_data = self.db_manager.get_recent_usage(hours=168)  # Last week

        df = pd.DataFrame(
            [
                {
                    "hour": r.timestamp.hour,
                    "day": r.timestamp.weekday(),
                    "device": r.device_type,
                    "consumption": r.consumption_kwh,
                }
                for r in usage_data
            ]
        )

        # Identify patterns
        self.user_profile = {
            "peak_usage_hours": df.groupby("hour")["consumption"]
            .mean()
            .nlargest(3)
            .index.tolist(),
            "high_consumption_devices": df.groupby("device")["consumption"]
            .sum()
            .nlargest(2)
            .index.tolist(),
            "weekend_vs_weekday": {
                "weekend": df[df["day"].isin([5, 6])]["consumption"].mean(),
                "weekday": df[~df["day"].isin([5, 6])]["consumption"].mean(),
            },
        }

        return self.user_profile

    def generate_personalized_tips(self):
        """
        Generate recommendations based on user profile
        """
        profile = self.build_user_profile()
        tips = []

        # Peak hour recommendations
        if any(hour in range(16, 21) for hour in profile["peak_usage_hours"]):
            tips.append(
                {
                    "category": "peak_shifting",
                    "tip": f"You use most energy during peak hours ({profile['peak_usage_hours']}). "
                    f"Consider shifting usage to off-peak times (11 PM - 6 AM) to save money.",
                    "potential_savings": "$15-25/month",
                }
            )

        # Device-specific tips
        if "EV" in profile["high_consumption_devices"]:
            tips.append(
                {
                    "category": "ev_optimization",
                    "tip": "Your EV charging is a major energy consumer. "
                    "Schedule charging during off-peak hours for 40% cost savings.",
                    "potential_savings": "$30-50/month",
                }
            )
        
        # HVAC tips
        if "HVAC" in profile["high_consumption_devices"]:
            tips.append(
                {
                    "category": "hvac_optimization",
                    "tip": "Your HVAC system uses significant energy. "
                    "Consider adjusting thermostat by 2-3°F and using programmable settings.",
                    "potential_savings": "$20-35/month",
                }
            )
        
        # Weekend vs weekday pattern
        if profile["weekend_vs_weekday"]["weekend"] > profile["weekend_vs_weekday"]["weekday"] * 1.2:
            tips.append(
                {
                    "category": "weekend_usage",
                    "tip": "Your weekend energy usage is 20% higher than weekdays. "
                    "Consider energy-efficient activities and appliance scheduling.",
                    "potential_savings": "$10-15/month",
                }
            )

        return tips
