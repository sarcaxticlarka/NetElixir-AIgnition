# NetElixir AIgnition: Probabilistic Revenue & ROAS Forecasting Utility

An AI-Assisted, technically sound, and operationally realistic forecasting utility built for digital marketing agencies. It ingests historical search, social, and performance ad campaigns, validates campaign naming consistency, maps channels (Google Ads, Microsoft Ads, and Meta Ads), models spend-revenue response curves, runs simulation projections, and generates causal AI-driven strategic summaries using Groq.

---

## 1. Architecture Overview

```mermaid
graph TD
    Data[data/ CSV files] --> Prep[src/preprocess.py]
    Prep --> Train[src/train.py]
    Train --> Pickle[pickle/model.pkl]
    Pickle --> Predict[src/predict.py]
    Predict --> Output[output/predictions.csv]
    
    Backend[src/server.py FastAPI] --> Pickle
    Backend --> LLM[src/llm_insights.py]
    Backend --> Opt[src/optimizer.py SciPy SLSQP]
    Frontend[frontend/ React UI] --> Backend
```

### Stack Detail
- **Frontend Stack**: Single Page Application built on **React** + **Vite** with **Vanilla CSS** (dark glassmorphic theme). Visualizations powered by **Recharts** (including Composed spend/revenue charts and forecast driver feature importance charts) and icons by **Lucide React**.
- **Backend Stack**: **FastAPI** + **Uvicorn** + **Pydantic** providing health endpoints, metadata, forecast simulation runs, AI causal summary hooks, and SciPy-powered SLSQP budget optimization.
- **Forecasting Pipeline**: Python-based engine (`pandas`, `numpy`, `scikit-learn`, `scipy`) that compares Log-Linear curves with Gradient Boosting regressors via walk-forward validation, extracts feature importances, and calculates confidence intervals via empirical block bootstrapping.
- **LLM Integration**: Integrates with the high-performance **Groq API** (using `requests` directly with `llama-3.3-70b-versatile`) to provide risk assessment and anomaly explanations, falling back to a structured rule-based engine when API credentials are absent.

---

## 2. Project Structure

```
NetElixir/
├── run.sh                  # Main CLI entry point for testing/evaluation
├── requirements.txt        # Pinned Python package dependencies
├── data/                   # Input data folder (Google, Meta, Bing CSVs)
├── pickle/
│   └── model.pkl           # Serialized trained model weights and metadata
├── src/
│   ├── preprocess.py       # Data parser, unit scaler, and anomaly detector
│   ├── models.py           # Lightweight log-linear spend-revenue curve model
│   ├── train.py            # Hierarchical pipeline fitter (campaign/type/channel/global)
│   ├── predict.py          # Vectorized forecasting and block bootstrapping engine
│   ├── optimizer.py        # SciPy SLSQP budget optimization solver
│   ├── llm_insights.py     # Groq client and rule-based insights fallback
│   └── server.py           # FastAPI backend server
└── frontend/
    ├── src/
    │   ├── App.jsx         # React application layout and charts interface
    │   ├── App.css         # UI Glassmorphic theme styles
    │   └── index.css       # Global stylesheet and Outfitters typography
    ├── dist/               # Built static production asset directory
    ├── vite.config.js
    └── package.json
```

---

## 3. Forecasting & Decision Intelligence Methodology

### Model: Log-Linear Spend-Revenue Response Curve
Each hierarchy level (campaign, campaign type, channel, global aggregate) fits an independent diminishing-returns curve via Ordinary Least Squares:
$$\log(\text{Revenue}_t + 1) = \beta_0 + \beta_1 \cdot \log(\text{Spend}_t + 1)$$
With $\beta_1$ constrained to $[0.0, 1.2]$ to model diminishing returns.

This model was chosen deliberately over a tree-ensemble (e.g. Gradient Boosting) alternative: it depends only on spend, so forecasting an entire horizon is a single vectorized computation rather than a day-by-day recursive loop, and the serialized model is small. That keeps both training and serving fast and memory-light — important for this submission's CLI scoring run and for hosting on constrained free-tier infrastructure (Render).

### Seasonality
Weekday and monthly seasonality multipliers are derived from the historical revenue series (normalized so the average multiplier is 1.0) and applied on top of the spend-revenue curve's base prediction for each forecasted day.

### SciPy Budget Optimization Engine
To maximize total blended revenue subject to a marketing budget constraint:
- **Solver**: SciPy's Sequential Least Squares Programming (SLSQP) optimizer (`scipy.optimize.minimize`).
- **Objective Function**: Minimizes the negative of the expected blended revenue over a forecasting horizon $H$ (30, 60, or 90 days).
- **Constraints**: Sum of channel spend (Google, Meta, Bing) must be less than or equal to the total target budget.
- **Bounds**: Restricts channel budgets between 0 and 3x baseline spending to prevent extreme extrapolation.

### Isolation Forest Anomaly Detection
To automatically isolate multivariate spend and tracking spikes:
- Fits a scikit-learn `IsolationForest` on daily features (`spend`, `revenue`, `CTR`, `CPC`, `ROAS`) per channel.
- Flags anomalous records (contamination factor = 0.3%) in the data validation logs.

### Probabilistic Bounds: Block Bootstrap Simulations
Rather than assuming residuals follow a normal distribution (which fails for sparse campaign data), we perform **1000 empirical block bootstrap simulations** on historical residuals:
- Daily residuals are sampled in continuous blocks (e.g., 30, 60, or 90 days) to preserve **temporal autocorrelation** (patterns in day-over-day tracking).
- At each step, a randomized residual block is added in log-space to the deterministic daily prediction.
- Daily results are summed to generate aggregate distributions.
- **$P_{10}$ (Lower Bound)** and **$P_{90}$ (Upper Bound)** are calculated from the 10th and 90th percentiles of the aggregate distributions.

### Hierarchical Fallbacks
To resolve the cold-start problem for low-volume campaigns, the model implements a cascade fallback:
$$\text{Campaign Model} \longrightarrow \text{Campaign Type Model} \longrightarrow \text{Channel Model} \longrightarrow \text{Global Model}$$

---

## 4. Setup & Running Instructions

### Python Version
This project is built, trained, and tested against **Python 3.14**. `requirements.txt` pins exact dependency versions against that interpreter — use a matching version to guarantee `pickle/model.pkl` unpickles correctly.

### CLI Predictions (Submission Evaluation)
The pipeline can be executed end-to-end via a single shell script — one invocation handles feature generation (via `src/preprocess.py`) and prediction (via `src/predict.py`) together. No internet access is required at run time; the trained model is committed under `pickle/model.pkl` and loaded directly.

```bash
# General format:
./run.sh <DATA_DIR> <MODEL_PATH> <OUTPUT_PATH>

# Run with defaults:
./run.sh
```

- **Positional Arguments**:
  - `DATA_DIR`: Folder containing input CSVs (default: `./data`)
  - `MODEL_PATH`: Serialized pickle file path (default: `./pickle/model.pkl`)
  - `OUTPUT_PATH`: Destination path for predictions (default: `./output/predictions.csv`)

`DATA_DIR` is read dynamically at run time (every `.csv` file in the folder is ingested by filename pattern, not hardcoded names) — replacing the contents of `data/` with a different dataset of the same schema (Google/Meta/Bing campaign stats) works without any code changes.

### Web Dashboard Application (Local Development)

#### Step 1: Set up the Python Environment
```bash
# Set up virtualenv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Step 2: Train the Model Pipeline
```bash
# Ingests data/ folder and exports pickle/model.pkl
python3 src/train.py
```

#### Step 3: Configure Groq API Key (Optional)
To activate the AI causal interpretation layer, add your API key:
```bash
export GROQ_API_KEY="your_api_key_here"
```

#### Step 4: Run the FastAPI Server
```bash
# Starts backend uvicorn server on port 8000
python3 src/server.py
```
Open your browser and navigate to **`http://localhost:8000/`** to view the live dashboard!

---

## 5. Limitations
1. **Attribution Source of Truth**: The utility assumes the provided channel CSV attribution counts are correct; it does not construct a custom multi-touch attribution (MTA) model.
2. **Closed-Loop Budget Tracking**: Default CLI predictions assume campaigns continue spending at their average daily rate calculated over the last 30 observed historical days.


Live url link : https://net-elixir-a-ignition.vercel.app/ 