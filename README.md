# EcoHome Energy Advisor

An AI-powered energy optimization agent that helps customers reduce electricity costs and environmental impact through personalized recommendations.

## Project Overview

EcoHome is a smart-home energy start-up that helps customers with solar panels, electric vehicles, and smart thermostats optimize their energy usage. The Energy Advisor agent provides personalized recommendations about when to run devices to minimize costs and carbon footprint.

### Key Features

- **Web Application**: Full-featured FastAPI web interface with interactive dashboards
- **AI Chat Interface**: Conversational agent powered by GPT-4o-mini and LangGraph
- **ML Predictions**: Prophet and Random Forest models for energy forecasting
- **Anomaly Detection**: Isolation Forest algorithm identifies unusual consumption patterns
- **Personalized Recommendations**: ML-powered tips based on user behavior analysis
- **Advanced RAG**: Hybrid retrieval with BM25, semantic search, and re-ranking
- **Weather Integration**: Hourly weather forecasts for solar generation prediction
- **Dynamic Pricing**: Time-of-day electricity pricing optimization
- **Historical Analysis**: Comprehensive energy usage pattern analysis
- **Multi-device Optimization**: Handles EVs, HVAC, appliances, and solar systems
- **Real-time Dashboards**: Interactive charts for usage, solar, and predictions

## Project Structure

```
ecohome_starter/
├── models/
│   ├── __init__.py
│   └── energy.py                      # Database models for energy data
├── data/
│   ├── documents/                     # Energy-saving tips and documents
│   └── energy_data.db                 # SQLite database
├── static/
│   └── index.html                     # Web UI frontend
├── app.py                             # FastAPI web application
├── agent.py                           # LangGraph ReAct agent
├── tools.py                           # Agent tools (weather, pricing, database, RAG)
├── rag_advanced.py                    # Advanced RAG with hybrid retrieval
├── predictions.py                     # ML models for energy forecasting
├── anomaly_detection.py               # Anomaly detection with Isolation Forest
├── personalized_recommendations.py    # ML-powered recommendation engine
├── requirements.txt                   # Python dependencies
├── 01_db_setup.ipynb                 # Database setup and sample data
├── 02_rag_setup.ipynb                # RAG pipeline setup
├── 03_run_and_evaluate.ipynb         # Agent testing and evaluation
└── README.md                          # This file
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

Create a `.env` file with your API keys:

```bash
VOCAREUM_API_KEY=your_vocareum_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Initialize the System

Execute the notebooks in order:

1. **01_db_setup.ipynb** - Set up the database and populate with sample data
2. **02_rag_setup.ipynb** - Configure the RAG pipeline for energy tips
3. **03_run_and_evaluate.ipynb** - Test and evaluate the agent

### 4. Run the Web Application

Start the FastAPI server:

```bash
python app.py
```

Or with uvicorn directly:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Access the application at `http://localhost:8000`

## Agent Capabilities

### Tools Available

- **Weather Forecast**: Get hourly weather predictions and solar irradiance
- **Electricity Pricing**: Access time-of-day pricing data
- **Energy Usage Query**: Retrieve historical consumption data
- **Solar Generation Query**: Get past solar production data
- **Energy Tips Search**: Find relevant energy-saving recommendations
- **Savings Calculator**: Compute potential cost savings

### Example Questions

The Energy Advisor can answer questions like:

- "When should I charge my electric car tomorrow to minimize cost and maximize solar power?"
- "What temperature should I set my thermostat on Wednesday afternoon if electricity prices spike?"
- "Suggest three ways I can reduce energy use based on my usage history."
- "How much can I save by running my dishwasher during off-peak hours?"

## Web Application Features

### API Endpoints

#### Energy Data
- `GET /api/energy/usage` - Historical energy usage with device breakdown
- `GET /api/energy/solar` - Solar generation data and trends
- `GET /api/energy/summary` - Weekly energy statistics
- `GET /api/energy/hourly` - Hourly consumption patterns

#### AI & ML Features
- `POST /api/chat` - Conversational AI agent interface
- `GET /api/predictions/weekly` - 7-day Prophet forecast
- `GET /api/predictions/hourly` - Next-day hourly predictions
- `GET /api/anomalies` - Unusual consumption detection
- `GET /api/recommendations/personalized` - ML-powered tips

#### External Data
- `GET /api/weather` - Weather forecast with solar irradiance
- `GET /api/electricity/prices` - Time-of-use pricing data

### Machine Learning Models

#### Energy Predictor
- **Prophet Model**: Time-series forecasting for weekly energy trends
- **Random Forest**: Hourly consumption predictions with feature engineering
- Features: hour, day of week, month, historical patterns

#### Anomaly Detector
- **Isolation Forest**: Detects unusual consumption patterns
- Identifies potential equipment issues or inefficiencies
- Configurable sensitivity and time windows

#### Recommendation Engine
- Analyzes user behavior patterns (peak hours, device usage)
- Generates personalized energy-saving recommendations
- Calculates potential savings for each recommendation

### Advanced RAG Pipeline

#### Hybrid Retrieval
- Combines BM25 (keyword) and semantic search
- Weighted scoring for optimal relevance

#### Re-Ranking
- Cross-encoder model improves result quality
- Relevance scoring for top results

#### Query Decomposition
- Breaks complex queries into sub-queries
- Multi-step retrieval for comprehensive answers

## Database Schema

### Energy Usage Table
- `timestamp`: When the energy was consumed
- `consumption_kwh`: Amount of energy used
- `device_type`: Type of device (EV, HVAC, appliance)
- `device_name`: Specific device name
- `cost_usd`: Cost at time of usage

### Solar Generation Table
- `timestamp`: When the energy was generated
- `generation_kwh`: Amount of solar energy produced
- `weather_condition`: Weather during generation
- `temperature_c`: Temperature at time of generation
- `solar_irradiance`: Solar irradiance level

## Learning Objectives

This project helps students learn:

1. **Web Application Development**: Building production-ready FastAPI applications
2. **AI Agent Development**: Creating LangGraph ReAct agents with tool usage
3. **Machine Learning**: Implementing Prophet, Random Forest, and Isolation Forest
4. **RAG Implementation**: Building advanced retrieval systems with hybrid search
5. **Database Design**: Creating schemas for energy management systems
6. **API Design**: RESTful API development with proper endpoints
7. **Evaluation Methods**: Testing and measuring agent performance
8. **Energy Optimization**: Understanding smart home energy management
9. **Full-Stack Integration**: Connecting frontend, backend, AI, and ML components

## Key Technologies

### Backend & API
- **FastAPI**: High-performance web framework
- **Uvicorn**: ASGI server for production deployment
- **Pydantic**: Data validation and serialization

### AI & Agent Framework
- **LangChain**: Agent framework and tool integration
- **LangGraph**: ReAct agent orchestration and workflow
- **OpenAI GPT-4o-mini**: Language model for chat and reasoning

### Machine Learning
- **Prophet**: Time-series forecasting (Meta/Facebook)
- **scikit-learn**: Random Forest, Isolation Forest
- **pandas & numpy**: Data processing and analysis

### RAG & Retrieval
- **ChromaDB**: Vector database for document retrieval
- **OpenAI Embeddings**: Text vectorization
- **rank-bm25**: Keyword-based search
- **sentence-transformers**: Cross-encoder re-ranking

### Database
- **SQLAlchemy**: Database ORM and management
- **SQLite**: Local database storage

## Evaluation Criteria

The agent is evaluated on:

- **Accuracy**: Correct information and calculations
- **Relevance**: Responses address the user's question
- **Completeness**: Comprehensive answers with actionable advice
- **Tool Usage**: Appropriate use of available tools
- **Reasoning**: Clear explanation of recommendations

## Getting Started

### Quick Start

1. **Set up environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize the database**:
   - Run `01_db_setup.ipynb` to create database and populate with sample data

4. **Set up RAG pipeline**:
   - Run `02_rag_setup.ipynb` to index energy-saving documents

5. **Start the web application**:
   ```bash
   python app.py
   ```
   Access at `http://localhost:8000`

### Full Development Workflow

1. **Run the notebooks in sequence**:
   - `01_db_setup.ipynb` - Initialize database and populate with sample data
   - `02_rag_setup.ipynb` - Set up RAG pipeline with energy-saving documents
   - `03_run_and_evaluate.ipynb` - Run comprehensive agent evaluation

2. **Review the evaluation report** to see:
   - Response quality metrics (accuracy, relevance, completeness, usefulness)
   - Tool usage effectiveness
   - Strengths and weaknesses
   - Recommendations for improvement

3. **Launch the web application**:
   - Start FastAPI server: `python app.py`
   - Access interactive dashboard and chat interface
   - Explore ML predictions and recommendations

4. **Test the features**:
   - Chat with the AI agent
   - View energy usage dashboards
   - Check weekly predictions
   - Review anomaly detection results
   - Get personalized recommendations

### Core Agent System
- LangGraph ReAct agent with GPT-4o-mini
- 7+ agent tools (weather, pricing, database, RAG)
- Advanced RAG with hybrid retrieval and re-ranking
- Comprehensive evaluation framework

### Web Application
- FastAPI backend with 11+ API endpoints
- Interactive web UI with real-time dashboards
- Chat interface for conversational AI
- Energy usage and solar generation visualizations

### Machine Learning Features
- Prophet model for weekly energy forecasting
- Random Forest for hourly predictions
- Isolation Forest for anomaly detection
- Personalized recommendation engine

### Data & Storage
- SQLite database with energy usage and solar generation tables
- ChromaDB vector store for RAG
- 7+ energy-saving tip documents
- 30 days of sample data generation

## Contributing

This is a learning project. Feel free to:
- Add new tools and capabilities
- Improve the evaluation metrics
- Enhance the RAG pipeline
- Add more sophisticated optimization algorithms

## License

This project is for educational purposes as part of the Udacity Course 2 curriculum.
