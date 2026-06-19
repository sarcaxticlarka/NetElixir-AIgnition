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
├── dataset/                # Input data folder (Google, Meta, Bing CSVs)
├── pickle/
│   └── model.pkl           # Serialized trained model weights and metadata
├── src/
│   ├── preprocess.py       # Data parser, unit scaler, anomaly detector, and lag feature generator
│   ├── models.py           # Shared log-linear and GBR model definitions
│   ├── train.py            # Hierarchical pipeline fitter with walk-forward validation
│   ├── predict.py          # Day-by-day recursive forecasting and block bootstrapping engine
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

### Model Selection: Walk-Forward Validation
Instead of relying on a single estimator, the system compares two distinct algorithms hierarchically (at the campaign, campaign type, channel, and global aggregate levels):
1. **Log-Linear Response Curve (OLS)**:
   $$\log(\text{Revenue}_t + 1) = \beta_0 + \beta_1 \cdot \log(\text{Spend}_t + 1)$$
   With $\beta_1$ constrained to $[0.0, 1.2]$ to model diminishing returns.
2. **Gradient Boosting Regressor (`HistGradientBoostingRegressor`)**:
   A non-linear ensemble tree model that captures complex feature interactions, holiday demand spikes, and multi-day spend lags.

**Walk-Forward Cross-Validation**:
- The model splits historical campaign time-series data using a 90% training and 10% test split.
- The algorithm calculates the Root Mean Squared Error (RMSE) of both estimators on the validation period.
- The model with the lowest validation RMSE is selected and retrained on the full dataset.

### Advanced Feature Engineering
For the Gradient Boosting Regressor, the pipeline engineers advanced temporal and efficiency features:
- **Spend Lags**: 7-day, 14-day, and 30-day daily spend to model delayed marketing decay.
- **Revenue Lags**: 7-day and 30-day daily revenue to capture momentum.
- **ROAS Lag**: 7-day ROAS to track efficiency trends.
- **Efficiency Metrics**: Daily Click-Through Rate (CTR), Cost Per Click (CPC), and Conversion Rate (CVR).
- **Seasonality & Holidays**: Weekday and monthly categorical features, combined with binary flags for major US retail holiday periods (Thanksgiving through Cyber Monday, Christmas peak Dec 20–26, and New Year).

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

### CLI Predictions (Submission Evaluation)
The pipeline can be executed end-to-end via a single shell script. It automatically generates 30, 60, and 90-day aggregate forecasts under the hood and outputs the prediction file.

```bash
# General format:
./run.sh <DATA_DIR> <MODEL_PATH> <OUTPUT_PATH>

# Run with defaults:
./run.sh
```

- **Positional Arguments**:
  - `DATA_DIR`: Folder containing input CSVs (default: `./dataset`)
  - `MODEL_PATH`: Serialized pickle file path (default: `./pickle/model.pkl`)
  - `OUTPUT_PATH`: Destination path for predictions (default: `./output/predictions.csv`)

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
# Ingests dataset folder and exports pickle/model.pkl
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
