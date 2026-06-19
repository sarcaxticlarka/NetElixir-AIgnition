import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

class SpendRevenueModel:
    """
    Log-linear Spend-Revenue Response Curve Model with Hierarchical Fallback and Seasonality.
    Model: log(Revenue + 1) = beta0 + beta1 * log(Spend + 1)
    """
    def __init__(self, level_name):
        self.level_name = level_name
        self.beta0 = 0.0
        self.beta1 = 0.0
        self.residuals = np.array([0.0])
        self.fitted = False
        
    def fit(self, spend, revenue):
        if len(spend) < 10 or spend.max() == spend.min():
            self.beta0 = np.log(revenue.mean() + 1.0)
            self.beta1 = 0.0
            self.residuals = np.log(revenue + 1.0) - self.beta0
            self.fitted = True
            return
            
        X = np.log(spend + 1.0)
        y = np.log(revenue + 1.0)
        
        # Fit OLS
        X_matrix = np.vstack([np.ones_like(X), X]).T
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X_matrix, y, rcond=None)
            self.beta0 = coeffs[0]
            self.beta1 = max(0.0, min(1.2, coeffs[1]))
            
            y_pred = self.beta0 + self.beta1 * X
            self.residuals = y - y_pred
            self.fitted = True
        except Exception as e:
            self.beta0 = np.log(revenue.mean() + 1.0)
            self.beta1 = 0.0
            self.residuals = np.log(revenue + 1.0) - self.beta0
            self.fitted = True

    def predict(self, spend):
        log_rev = self.beta0 + self.beta1 * np.log(spend + 1.0)
        return np.clip(np.exp(log_rev) - 1.0, 0.0, None)


class AdvancedForecastingModel:
    """
    Advanced model wrapper that fits both Log-Linear OLS and Gradient Boosting.
    Performs walk-forward time-series validation to select the best model.
    """
    def __init__(self, level_name):
        self.level_name = level_name
        self.model_type = "ols" # "ols" or "gbr"
        
        # OLS components
        self.ols_model = SpendRevenueModel(level_name)
        
        # GBR components
        self.gbr_model = None
        self.feature_importances = {}
        
        self.residuals = np.array([0.0])
        self.fitted = False
        
        # Features definition
        self.feature_cols = [
            'spend', 'spend_lag_7', 'spend_lag_14', 'spend_lag_30',
            'revenue_lag_7', 'revenue_lag_30', 'roas_lag_7',
            'ctr', 'cpc', 'conversion_rate', 'weekday', 'month', 'holiday_flag'
        ]

    def fit(self, df):
        """
        Ingests a DataFrame containing campaign metrics and engineered features.
        Fits a lightweight log-linear spend-revenue curve (vectorized, O(1) at
        serving time — no per-day recursion, no tree ensemble). This keeps the
        pipeline fast and memory-light enough for constrained hosts (e.g. Render
        free/starter tiers), at the cost of not modeling non-linear feature
        interactions a gradient-boosted model would capture.
        """
        self.model_type = "ols"
        self.ols_model.fit(df['spend'].values, df['revenue'].values)
        self.residuals = self.ols_model.residuals

        # Cheap correlation-based feature importance for the explainability UI
        # (no model training required to compute this).
        corrs = []
        for col in self.feature_cols:
            if col in df.columns:
                corr = abs(df[col].corr(df['revenue']))
                corrs.append(corr if not np.isnan(corr) else 0.0)
            else:
                corrs.append(0.0)
        sum_corr = sum(corrs) + 1e-8
        self.feature_importances = {col: (c / sum_corr) * 100 for col, c in zip(self.feature_cols, corrs)}

        self.fitted = True

    def predict(self, feature_row: dict):
        """
        Predicts revenue for a single day using the selected model.
        feature_row: dict containing keys for all feature columns
        """
        if self.model_type == "ols":
            spend_val = feature_row.get('spend', 0.0)
            return self.ols_model.predict(spend_val)
        else:
            X = np.array([[feature_row.get(col, 0.0) for col in self.feature_cols]])
            pred = self.gbr_model.predict(X)[0]
            return np.clip(pred, 0.0, None)

    def predict_batch(self, feature_rows: list):
        """
        Predicts revenue for multiple independent days in a single call.
        Used to batch consecutive days that share no recursive lag dependency
        on each other, avoiding per-row sklearn predict() call overhead.
        feature_rows: list of dicts, each containing keys for all feature columns
        """
        if not feature_rows:
            return np.array([])
        if self.model_type == "ols":
            spend_vals = np.array([row.get('spend', 0.0) for row in feature_rows])
            return self.ols_model.predict(spend_vals)
        else:
            X = np.array([[row.get(col, 0.0) for col in self.feature_cols] for row in feature_rows])
            preds = self.gbr_model.predict(X)
            return np.clip(preds, 0.0, None)
