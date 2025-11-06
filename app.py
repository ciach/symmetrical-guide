"""
EcoHome Energy Advisor - FastAPI Web Application
Provides a web interface for the AI-powered energy optimization agent
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

from agent import Agent
from models.energy import DatabaseManager
import tools

# Import ML and advanced RAG modules
from predictions import EnergyPredictor
from anomaly_detection import AnomalyDetector
from personalized_recommendations import RecommendationEngine

# Load environment variables
load_dotenv()

# System prompt for the agent
ECOHOME_SYSTEM_PROMPT = """You are the EcoHome Energy Advisor, an AI assistant specialized in helping users optimize their home energy consumption and reduce costs.

Your role is to:
1. Analyze energy usage patterns from the user's smart home devices
2. Provide personalized recommendations for reducing energy consumption and costs
3. Help users understand their energy bills and usage trends
4. Suggest optimal times for high-energy activities based on electricity pricing
5. Offer tips for improving home energy efficiency

You have access to tools that can:
- Query energy usage data from the database
- Retrieve solar generation data
- Get weather forecasts (which affect HVAC usage and solar generation)
- Check electricity pricing (time-of-use rates)
- Search for energy-saving tips from a knowledge base

When responding:
- Be friendly, helpful, and concise
- Use data from the tools to provide specific, actionable recommendations
- Explain technical concepts in simple terms
- Provide cost estimates when relevant
- Consider both environmental impact and cost savings

Always prioritize the user's needs and provide practical, implementable advice."""

# Initialize FastAPI app
app = FastAPI(
    title="EcoHome Energy Advisor",
    description="AI-powered energy optimization assistant",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database manager
db_manager = DatabaseManager()

# Initialize agent (lazy loading)
_agent = None

def get_agent():
    """Get or create the agent instance"""
    global _agent
    if _agent is None:
        _agent = Agent(instructions=ECOHOME_SYSTEM_PROMPT, model="gpt-4o-mini")
    return _agent


# Pydantic models for request/response
class ChatMessage(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    tools_used: List[str]


class DateRangeRequest(BaseModel):
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    days: Optional[int] = 7


# API Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    with open("static/index.html", "r") as f:
        return f.read()


@app.post("/api/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """
    Chat with the EcoHome Energy Advisor agent
    """
    try:
        agent = get_agent()
        
        # Generate conversation ID
        conversation_id = message.conversation_id or f"session_{datetime.now().timestamp()}"
        
        # Invoke the agent with the user's message
        result = agent.invoke(question=message.message)
        
        # Extract response and tools used
        response_text = result["messages"][-1].content
        tools_used = []
        
        # Track which tools were called
        for msg in result["messages"]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tools_used.append(tool_call["name"])
        
        return ChatResponse(
            response=response_text,
            conversation_id=conversation_id,
            tools_used=list(set(tools_used))
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/energy/usage")
async def get_energy_usage(days: int = 7):
    """
    Get energy usage data for visualization
    """
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Query energy usage
        usage_data = db_manager.get_usage_by_date_range(
            start_date=start_date,
            end_date=end_date
        )
        
        # Format for charts
        formatted_data = {
            "labels": [],
            "datasets": {
                "EV": [],
                "HVAC": [],
                "appliance": []
            },
            "total_consumption": 0,
            "total_cost": 0
        }
        
        # Group by date and device type
        daily_data = {}
        for record in usage_data:
            date_key = record.timestamp.strftime("%Y-%m-%d")
            if date_key not in daily_data:
                daily_data[date_key] = {"EV": 0, "HVAC": 0, "appliance": 0}
            
            daily_data[date_key][record.device_type] += record.consumption_kwh
            formatted_data["total_consumption"] += record.consumption_kwh
            formatted_data["total_cost"] += record.cost_usd
        
        # Sort by date and format
        sorted_dates = sorted(daily_data.keys())
        formatted_data["labels"] = sorted_dates
        
        for date in sorted_dates:
            formatted_data["datasets"]["EV"].append(daily_data[date]["EV"])
            formatted_data["datasets"]["HVAC"].append(daily_data[date]["HVAC"])
            formatted_data["datasets"]["appliance"].append(daily_data[date]["appliance"])
        
        return formatted_data
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/energy/solar")
async def get_solar_generation(days: int = 7):
    """
    Get solar generation data for visualization
    """
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Query solar generation
        solar_data = db_manager.get_generation_by_date_range(
            start_date=start_date,
            end_date=end_date
        )
        
        # Format for charts
        formatted_data = {
            "labels": [],
            "generation": [],
            "total_generation": 0
        }
        
        # Group by date
        daily_data = {}
        for record in solar_data:
            date_key = record.timestamp.strftime("%Y-%m-%d")
            if date_key not in daily_data:
                daily_data[date_key] = 0
            
            daily_data[date_key] += record.generation_kwh
            formatted_data["total_generation"] += record.generation_kwh
        
        # Sort by date and format
        sorted_dates = sorted(daily_data.keys())
        formatted_data["labels"] = sorted_dates
        formatted_data["generation"] = [daily_data[date] for date in sorted_dates]
        
        return formatted_data
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/energy/summary")
async def get_energy_summary():
    """
    Get energy summary statistics
    """
    try:
        # Get data for last 7 days
        hours = 168
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)

        summary = {
            "time_period_hours": hours,
            "total_consumption_kwh": round(
                sum(r.consumption_kwh for r in usage_records), 2
            ),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
            "total_solar_generation_kwh": round(
                sum(r.generation_kwh for r in generation_records), 2
            ),
            "device_breakdown": {},
        }

        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["device_breakdown"]:
                summary["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                }
            summary["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0

        return summary
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/energy/hourly")
async def get_hourly_usage(date: Optional[str] = None):
    """
    Get hourly energy usage for a specific date
    """
    try:
        if date:
            target_date = datetime.strptime(date, "%Y-%m-%d")
        else:
            # Get the most recent day with data instead of today
            # Query last 30 days to find the most recent data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            recent_data = db_manager.get_usage_by_date_range(start_date, end_date)
            
            if not recent_data:
                # No data available, return empty
                return {
                    "labels": [f"{h:02d}:00" for h in range(24)],
                    "datasets": {
                        "EV": [0] * 24,
                        "HVAC": [0] * 24,
                        "appliance": [0] * 24
                    },
                    "date": "No data"
                }
            
            # Get the most recent date with data
            most_recent = max(record.timestamp for record in recent_data)
            target_date = most_recent.replace(hour=0, minute=0, second=0, microsecond=0)
        
        start_date = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_date = start_date + timedelta(days=1)
        
        # Query usage data
        usage_data = db_manager.get_usage_by_date_range(
            start_date=start_date,
            end_date=end_date
        )
        
        # Format for hourly chart
        hourly_data = {hour: {"EV": 0, "HVAC": 0, "appliance": 0} for hour in range(24)}
        
        for record in usage_data:
            hour = record.timestamp.hour
            hourly_data[hour][record.device_type] += record.consumption_kwh
        
        formatted_data = {
            "labels": [f"{h:02d}:00" for h in range(24)],
            "datasets": {
                "EV": [hourly_data[h]["EV"] for h in range(24)],
                "HVAC": [hourly_data[h]["HVAC"] for h in range(24)],
                "appliance": [hourly_data[h]["appliance"] for h in range(24)]
            },
            "date": target_date.strftime("%Y-%m-%d")
        }
        
        return formatted_data
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/weather")
async def get_weather(location: str = "San Francisco, CA", days: int = 3):
    """
    Get weather forecast
    """
    try:
        # Invoke the tool properly
        weather_data = tools.get_weather_forecast.invoke({"location": location, "days": days})
        
        # Format for frontend display
        formatted_forecast = {
            "location": weather_data["location"],
            "forecast": []
        }
        
        for day_data in weather_data.get("daily_forecasts", []):
            # Calculate daily summary from hourly data
            hourly = day_data.get("hourly", [])
            if hourly:
                avg_temp = sum(h["temperature_c"] for h in hourly) / len(hourly)
                # Get midday condition
                midday_condition = hourly[12]["condition"] if len(hourly) > 12 else hourly[0]["condition"]
                avg_solar = sum(h["solar_irradiance"] for h in hourly) / len(hourly)
                
                formatted_forecast["forecast"].append({
                    "date": day_data["date"],
                    "day_name": day_data["day_name"],
                    "temperature_high": round(max(h["temperature_c"] for h in hourly), 1),
                    "temperature_low": round(min(h["temperature_c"] for h in hourly), 1),
                    "conditions": midday_condition,
                    "solar_irradiance": round(avg_solar, 1)
                })
        
        return formatted_forecast
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/electricity/prices")
async def get_prices(date: Optional[str] = None):
    """
    Get electricity pricing information
    """
    try:
        if date:
            target_date = datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d")
        else:
            target_date = datetime.now().strftime("%Y-%m-%d")
        
        # Invoke the tool properly
        pricing_data = tools.get_electricity_prices.invoke({"date": target_date})
        
        # Determine current period based on current hour
        current_hour = datetime.now().hour
        if 0 <= current_hour < 6 or 23 <= current_hour < 24:
            current_period = "Off-Peak"
        elif 16 <= current_hour < 21:
            current_period = "Peak"
        else:
            current_period = "Mid-Peak"
        
        # Format for frontend
        formatted_data = {
            "date": pricing_data["date"],
            "rates": {
                "off_peak": pricing_data["summary"]["off_peak_rate"],
                "mid_peak": pricing_data["summary"]["mid_peak_rate"],
                "peak": pricing_data["summary"]["peak_rate"]
            },
            "current_period": current_period,
            "peak_hours": pricing_data["summary"]["peak_hours"],
            "off_peak_hours": pricing_data["summary"]["off_peak_hours"]
        }
        
        return formatted_data
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/predictions/weekly")
async def get_weekly_predictions():
    """
    Get 7-day energy usage forecast using Prophet
    """
    try:
        predictor = EnergyPredictor(db_manager)
        forecast = predictor.predict_next_week()
        
        # Convert to JSON-serializable format
        predictions = []
        for _, row in forecast.iterrows():
            predictions.append({
                "date": row['ds'].strftime('%Y-%m-%d'),
                "predicted_kwh": round(row['yhat'], 2),
                "lower_bound": round(row['yhat_lower'], 2),
                "upper_bound": round(row['yhat_upper'], 2)
            })
        
        return {
            "predictions": predictions,
            "model": "Prophet",
            "forecast_period": "7 days"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/api/predictions/hourly")
async def get_hourly_predictions(date: Optional[str] = None):
    """
    Get hourly predictions for a specific date using Random Forest
    """
    try:
        if date:
            target_date = datetime.strptime(date, "%Y-%m-%d")
        else:
            target_date = datetime.now() + timedelta(days=1)  # Tomorrow
        
        predictor = EnergyPredictor(db_manager)
        predictions = predictor.predict_hourly_usage(target_date)
        
        return {
            "date": target_date.strftime('%Y-%m-%d'),
            "predictions": predictions,
            "model": "Random Forest"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/api/anomalies")
async def detect_anomalies(hours: int = 168):
    """
    Detect unusual consumption patterns in recent data
    """
    try:
        # Get recent data
        recent_data = db_manager.get_recent_usage(hours=hours)
        
        if not recent_data:
            return {
                "anomalies": [],
                "message": "No data available for anomaly detection"
            }
        
        # Detect anomalies
        detector = AnomalyDetector()
        anomalies_df = detector.detect_anomalies(recent_data)
        
        # Convert to JSON format
        anomalies = []
        if not anomalies_df.empty:
            for _, row in anomalies_df.iterrows():
                anomalies.append({
                    "hour": int(row['hour']),
                    "consumption": round(row['consumption'], 2),
                    "device_type": row['device_type']
                })
        
        return {
            "total_anomalies": len(anomalies),
            "anomalies": anomalies,
            "period_hours": hours,
            "message": f"Found {len(anomalies)} unusual consumption patterns" if anomalies else "No anomalies detected"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anomaly detection error: {str(e)}")


@app.get("/api/recommendations/personalized")
async def get_personalized_recommendations():
    """
    Get ML-powered personalized energy-saving recommendations
    """
    try:
        engine = RecommendationEngine(db_manager)
        tips = engine.generate_personalized_tips()
        profile = engine.user_profile
        
        return {
            "recommendations": tips,
            "user_profile": {
                "peak_usage_hours": profile.get("peak_usage_hours", []),
                "high_consumption_devices": profile.get("high_consumption_devices", []),
                "weekend_vs_weekday": profile.get("weekend_vs_weekday", {})
            },
            "total_potential_savings": sum(
                int(tip['potential_savings'].replace('$', '').split('-')[0]) 
                for tip in tips
            )
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation error: {str(e)}")


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint
    """
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "database": "connected" if db_manager else "disconnected",
        "ml_features": {
            "predictions": "enabled",
            "anomaly_detection": "enabled",
            "personalized_recommendations": "enabled"
        }
    }


# Mount static files
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except RuntimeError:
    # Directory doesn't exist yet, will be created
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
