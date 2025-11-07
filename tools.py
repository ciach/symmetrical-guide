"""
Tools for EcoHome Energy Advisor Agent
"""

import os
import json
import random
from datetime import datetime, timedelta
from typing import Dict, Any
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models.energy import DatabaseManager

# Initialize database manager
db_manager = DatabaseManager()


# TODO: Implement get_weather_forecast tool
@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days.

    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast (1-7)

    Returns:
        Dict[str, Any]: Weather forecast data including temperature, conditions, and solar irradiance
        E.g:
        forecast = {
            "location": ...,
            "forecast_days": ...,
            "current": {
                "temperature_c": ...,
                "condition": random.choice(["sunny", "partly_cloudy", "cloudy"]),
                "humidity": ...,
                "wind_speed": ...
            },
            "hourly": [
                {
                    "hour": ..., # for hour in range(24)
                    "temperature_c": ...,
                    "condition": ...,
                    "solar_irradiance": ...,
                    "humidity": ...,
                    "wind_speed": ...
                },
            ]
        }
    """
    # Mock weather API - generates realistic weather forecast data
    days = min(max(1, days), 7)  # Limit to 1-7 days
    
    # Current weather
    current_temp = random.uniform(15, 30)
    current_condition = random.choice(["sunny", "partly_cloudy", "cloudy", "rainy"])
    
    forecast = {
        "location": location,
        "forecast_days": days,
        "current": {
            "temperature_c": round(current_temp, 1),
            "condition": current_condition,
            "humidity": random.randint(40, 80),
            "wind_speed": round(random.uniform(5, 25), 1)
        },
        "daily_forecasts": []
    }
    
    # Generate daily forecasts
    for day in range(days):
        date = datetime.now() + timedelta(days=day)
        base_temp = random.uniform(15, 30)
        
        # Generate hourly data for each day
        hourly_data = []
        for hour in range(24):
            # Temperature variation throughout the day
            hour_temp_variation = 5 * (1 - abs(hour - 12) / 12)  # Peak at noon
            temp = base_temp + hour_temp_variation + random.uniform(-2, 2)
            
            # Weather condition (more likely to be sunny during day)
            if 6 <= hour <= 18:
                condition = random.choices(
                    ["sunny", "partly_cloudy", "cloudy", "rainy"],
                    weights=[0.4, 0.3, 0.2, 0.1]
                )[0]
            else:
                condition = random.choices(
                    ["clear", "partly_cloudy", "cloudy", "rainy"],
                    weights=[0.3, 0.3, 0.3, 0.1]
                )[0]
            
            # Solar irradiance (W/m²) - only during daylight
            if 6 <= hour <= 18:
                hour_factor = 1 - abs(hour - 12) / 6  # Peak at noon
                base_irradiance = 1000 * hour_factor
                
                # Adjust for weather
                weather_multiplier = {
                    "sunny": 1.0,
                    "clear": 1.0,
                    "partly_cloudy": 0.6,
                    "cloudy": 0.3,
                    "rainy": 0.1
                }.get(condition, 0.5)
                
                solar_irradiance = base_irradiance * weather_multiplier
            else:
                solar_irradiance = 0
            
            hourly_data.append({
                "hour": hour,
                "temperature_c": round(temp, 1),
                "condition": condition,
                "solar_irradiance": round(solar_irradiance, 1),
                "humidity": random.randint(40, 80),
                "wind_speed": round(random.uniform(5, 25), 1)
            })
        
        forecast["daily_forecasts"].append({
            "date": date.strftime("%Y-%m-%d"),
            "day_name": date.strftime("%A"),
            "hourly": hourly_data
        })
    
    return forecast


# TODO: Implement get_electricity_prices tool
@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """
    Get electricity prices for a specific date or current day.

    Args:
        date (str): Date in YYYY-MM-DD format (defaults to today)

    Returns:
        Dict[str, Any]: Electricity pricing data with hourly rates
        E.g:
        prices = {
            "date": ...,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "hourly_rates": [
                {
                    "hour": .., # for hour in range(24)
                    "rate": ..,
                    "period": ..,
                    "demand_charge": ...
                }
            ]
        }
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    # Mock electricity pricing - time-of-use rates
    # Base prices per kWh
    off_peak_rate = 0.10  # 11 PM - 6 AM
    mid_peak_rate = 0.15  # 6 AM - 4 PM and 9 PM - 11 PM
    peak_rate = 0.25      # 4 PM - 9 PM
    
    hourly_rates = []
    
    for hour in range(24):
        # Determine rate period and pricing
        if 0 <= hour < 6 or 23 <= hour < 24:
            # Off-peak (11 PM - 6 AM)
            period = "off_peak"
            rate = off_peak_rate
            demand_charge = 0.0
        elif 16 <= hour < 21:
            # Peak (4 PM - 9 PM)
            period = "peak"
            rate = peak_rate
            demand_charge = 0.05  # Additional demand charge during peak
        else:
            # Mid-peak
            period = "mid_peak"
            rate = mid_peak_rate
            demand_charge = 0.02
        
        # Add some random variation (±5%)
        rate_variation = rate * random.uniform(-0.05, 0.05)
        final_rate = round(rate + rate_variation, 4)
        
        hourly_rates.append({
            "hour": hour,
            "rate": final_rate,
            "period": period,
            "demand_charge": demand_charge
        })
    
    prices = {
        "date": date,
        "pricing_type": "time_of_use",
        "currency": "USD",
        "unit": "per_kWh",
        "hourly_rates": hourly_rates,
        "summary": {
            "off_peak_rate": off_peak_rate,
            "mid_peak_rate": mid_peak_rate,
            "peak_rate": peak_rate,
            "peak_hours": "4 PM - 9 PM",
            "off_peak_hours": "11 PM - 6 AM"
        }
    }
    
    return prices


@tool
def query_energy_usage(
    start_date: str, end_date: str, device_type: str = None
) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type filter (e.g., "EV", "HVAC", "appliance")

    Returns:
        Dict[str, Any]: Energy usage data with consumption details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_usage_by_date_range(start_dt, end_dt)

        if device_type:
            records = [r for r in records if r.device_type == device_type]

        usage_data = {
            "start_date": start_date,
            "end_date": end_date,
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "records": [],
        }

        for record in records:
            usage_data["records"].append(
                {
                    "timestamp": record.timestamp.isoformat(),
                    "consumption_kwh": record.consumption_kwh,
                    "device_type": record.device_type,
                    "device_name": record.device_name,
                    "cost_usd": record.cost_usd,
                }
            )

        return usage_data
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}


@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format

    Returns:
        Dict[str, Any]: Solar generation data with production details
    """
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

        records = db_manager.get_generation_by_date_range(start_dt, end_dt)

        generation_data = {
            "start_date": start_date,
            "end_date": end_date,
            "total_records": len(records),
            "total_generation_kwh": round(sum(r.generation_kwh for r in records), 2),
            "average_daily_generation": round(
                sum(r.generation_kwh for r in records)
                / max(1, (end_dt - start_dt).days),
                2,
            ),
            "records": [],
        }

        for record in records:
            generation_data["records"].append(
                {
                    "timestamp": record.timestamp.isoformat(),
                    "generation_kwh": record.generation_kwh,
                    "weather_condition": record.weather_condition,
                    "temperature_c": record.temperature_c,
                    "solar_irradiance": record.solar_irradiance,
                }
            )

        return generation_data
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}


@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.

    Args:
        hours (int): Number of hours to look back (default 24)

    Returns:
        Dict[str, Any]: Summary of recent energy data
    """
    try:
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)

        summary = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": round(
                    sum(r.consumption_kwh for r in usage_records), 2
                ),
                "total_cost_usd": round(sum(r.cost_usd or 0 for r in usage_records), 2),
                "device_breakdown": {},
            },
            "generation": {
                "total_generation_kwh": round(
                    sum(r.generation_kwh for r in generation_records), 2
                ),
                "average_weather": "sunny" if generation_records else "unknown",
            },
        }

        # Calculate device breakdown
        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0,
                    "cost_usd": 0,
                    "records": 0,
                }
            summary["usage"]["device_breakdown"][device][
                "consumption_kwh"
            ] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += (
                record.cost_usd or 0
            )
            summary["usage"]["device_breakdown"][device]["records"] += 1

        # Round the breakdown values
        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)

        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}


@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG.

    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return

    Returns:
        Dict[str, Any]: Relevant energy tips and best practices
    """
    try:
        # Initialize vector store if it doesn't exist
        persist_directory = "data/vectorstore"
        if not os.path.exists(persist_directory):
            os.makedirs(persist_directory)

        # Load documents if vector store doesn't exist
        if not os.path.exists(os.path.join(persist_directory, "chroma.sqlite3")):
            # Load all documents from data/documents directory
            from langchain_community.document_loaders import DirectoryLoader
            
            documents = []
            documents_dir = "data/documents"
            
            # Load all .txt files
            if os.path.exists(documents_dir):
                txt_loader = DirectoryLoader(
                    documents_dir,
                    glob="**/*.txt",
                    loader_cls=TextLoader,
                )
                txt_docs = txt_loader.load()
                documents.extend(txt_docs)
                
                # Load all .pdf files if any exist
                try:
                    from langchain_community.document_loaders import PyPDFLoader
                    pdf_loader = DirectoryLoader(
                        documents_dir,
                        glob="**/*.pdf",
                        loader_cls=PyPDFLoader,
                    )
                    pdf_docs = pdf_loader.load()
                    documents.extend(pdf_docs)
                except:
                    pass  # PDFs are optional

            # Split documents
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200
            )
            splits = text_splitter.split_documents(documents)

            # Create vector store
            embeddings = OpenAIEmbeddings()
            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                persist_directory=persist_directory,
            )
        else:
            # Load existing vector store
            embeddings = OpenAIEmbeddings()
            vectorstore = Chroma(
                persist_directory=persist_directory, embedding_function=embeddings
            )

        # Search for relevant documents
        docs = vectorstore.similarity_search(query, k=max_results)

        results = {"query": query, "total_results": len(docs), "tips": []}

        for i, doc in enumerate(docs):
            results["tips"].append(
                {
                    "rank": i + 1,
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "relevance_score": (
                        "high" if i < 2 else "medium" if i < 4 else "low"
                    ),
                }
            )

        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}


@tool
def calculate_energy_savings(
    device_type: str,
    current_usage_kwh: float,
    optimized_usage_kwh: float,
    price_per_kwh: float = 0.12,
) -> Dict[str, Any]:
    """
    Calculate potential energy savings from optimization.

    Args:
        device_type (str): Type of device being optimized
        current_usage_kwh (float): Current energy usage in kWh
        optimized_usage_kwh (float): Optimized energy usage in kWh
        price_per_kwh (float): Price per kWh (default 0.12)

    Returns:
        Dict[str, Any]: Savings calculation results
    """
    savings_kwh = current_usage_kwh - optimized_usage_kwh
    savings_usd = savings_kwh * price_per_kwh
    savings_percentage = (
        (savings_kwh / current_usage_kwh) * 100 if current_usage_kwh > 0 else 0
    )

    return {
        "device_type": device_type,
        "current_usage_kwh": current_usage_kwh,
        "optimized_usage_kwh": optimized_usage_kwh,
        "savings_kwh": round(savings_kwh, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_percentage": round(savings_percentage, 1),
        "price_per_kwh": price_per_kwh,
        "annual_savings_usd": round(savings_usd * 365, 2),
    }


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings,
]
