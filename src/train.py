import os
import pickle
import numpy as np
import pandas as pd
from preprocess import load_and_preprocess_all, engineer_features
from models import AdvancedForecastingModel

def aggregate_and_engineer(df, groupby_cols):
    """
    Groups the dataframe by date and specified columns, sums metrics,
    and runs feature engineering to get correct time-series lags and metrics.
    """
    daily = df.groupby(['date'] + groupby_cols).agg({
        'spend': 'sum',
        'revenue': 'sum',
        'clicks': 'sum',
        'impressions': 'sum',
        'conversions': 'sum',
        'daily_budget': 'sum'
    }).reset_index()
    # Create unique identifier for the group
    daily['campaign_id'] = daily[groupby_cols].astype(str).agg('_'.join, axis=1)
    daily['campaign_name'] = daily['campaign_id']
    daily['campaign_type'] = daily['campaign_id']
    return engineer_features(daily)

def train_forecasting_pipeline(data_dir, output_model_path):
    """
    Trains advanced ML models for all campaigns, campaign types, channels, and global blended aggregate.
    Benchmarks models using walk-forward validation and saves weights, lags metadata, and feature importances.
    """
    print("Ingesting datasets and engineering advanced lags/holiday features...")
    df, report = load_and_preprocess_all(data_dir)
    
    # Seasonality weights (weekday & month)
    # We still keep these as baseline features/multipliers
    df['weekday'] = df['date'].dt.weekday + 1
    df['month'] = df['date'].dt.month
    
    # Calculate global baseline seasonality
    df['revenue_rolling'] = df['revenue'].rolling(window=30, center=True, min_periods=1).mean()
    df['ratio'] = df['revenue'] / (df['revenue_rolling'] + 1e-5)
    
    weekday_factors = df.groupby('weekday')['ratio'].mean().to_dict()
    mean_w = sum(weekday_factors.values()) / 7.0
    weekday_factors = {k: v / (mean_w + 1e-8) for k, v in weekday_factors.items()}
    
    month_factors = df.groupby('month')['ratio'].mean().to_dict()
    mean_m = sum(month_factors.values()) / 12.0
    month_factors = {k: v / (mean_m + 1e-8) for k, v in month_factors.items()}
    
    for w in range(1, 8):
        if w not in weekday_factors: weekday_factors[w] = 1.0
    for m in range(1, 13):
        if m not in month_factors: month_factors[m] = 1.0
        
    models = {
        'campaign': {},
        'campaign_type': {},
        'channel': {},
        'aggregate': None
    }
    
    # Store feature importances for explainability UI
    feature_importances = {
        'campaign': {},
        'campaign_type': {},
        'channel': {},
        'aggregate': None
    }
    
    history = {
        'campaign_shares': {},
        'type_shares': {},
        'channel_shares': {},
        'last_30d_avg_spend': {},
        'campaign_metadata': {},
        'last_observed_metrics': {} # crucial for prediction lags
    }
    
    max_date = df['date'].max()
    last_30d_df = df[df['date'] > (max_date - pd.Timedelta(days=30))]
    total_last_30d_spend = last_30d_df['spend'].sum()
    
    # Save last observed 30 days of metrics per campaign to seed prediction lags
    for camp_id in df['campaign_id'].unique():
        camp_full = df[df['campaign_id'] == camp_id].sort_values(by='date')
        # We save the last 30 rows of metrics
        history['last_observed_metrics'][camp_id] = camp_full.tail(30)[
            ['date', 'spend', 'revenue', 'clicks', 'impressions', 'conversions']
        ].to_dict(orient="records")
        
    # --- 1. CHANNEL MODELS ---
    for channel in df['channel'].unique():
        c_df = df[df['channel'] == channel]
        c_last_30d = last_30d_df[last_30d_df['channel'] == channel]
        
        history['channel_shares'][channel] = c_last_30d['spend'].sum() / (total_last_30d_spend + 1e-8)
        history['last_30d_avg_spend'][f"channel_{channel}"] = c_last_30d['spend'].sum() / 30.0
        
        # Aggregate and fit model
        c_engineered = aggregate_and_engineer(c_df, ['channel'])
        m = AdvancedForecastingModel(f"channel_{channel}")
        m.fit(c_engineered)
        models['channel'][channel] = m
        feature_importances['channel'][channel] = m.feature_importances
        
        # --- 2. CAMPAIGN TYPE MODELS ---
        types = c_df['campaign_type'].unique()
        for ctype in types:
            ct_df = c_df[c_df['campaign_type'] == ctype]
            ct_last_30d = c_last_30d[c_last_30d['campaign_type'] == ctype]
            type_key = f"{channel}_{ctype}"
            
            history['type_shares'][type_key] = ct_last_30d['spend'].sum() / (c_last_30d['spend'].sum() + 1e-8)
            history['last_30d_avg_spend'][f"type_{type_key}"] = ct_last_30d['spend'].sum() / 30.0
            
            ct_engineered = aggregate_and_engineer(ct_df, ['channel', 'campaign_type'])
            m_type = AdvancedForecastingModel(f"type_{type_key}")
            m_type.fit(ct_engineered)
            models['campaign_type'][type_key] = m_type
            feature_importances['campaign_type'][type_key] = m_type.feature_importances
            
            # --- 3. CAMPAIGN MODELS ---
            camps = ct_df['campaign_id'].unique()
            for camp_id in camps:
                camp_df = ct_df[ct_df['campaign_id'] == camp_id]
                camp_last_30d = ct_last_30d[ct_last_30d['campaign_id'] == camp_id]
                camp_name = camp_df['campaign_name'].iloc[0] if not camp_df.empty else ""
                
                history['campaign_metadata'][camp_id] = {
                    'name': camp_name,
                    'type': ctype,
                    'channel': channel
                }
                history['campaign_shares'][camp_id] = camp_last_30d['spend'].sum() / (ct_last_30d['spend'].sum() + 1e-8)
                history['last_30d_avg_spend'][f"camp_{camp_id}"] = camp_last_30d['spend'].sum() / 30.0
                
                # Fit campaign model directly on its engineered rows
                m_camp = AdvancedForecastingModel(f"camp_{camp_id}")
                m_camp.fit(camp_df)
                models['campaign'][camp_id] = m_camp
                feature_importances['campaign'][camp_id] = m_camp.feature_importances

    # --- 4. GLOBAL AGGREGATE MODEL ---
    global_engineered = aggregate_and_engineer(df, [])
    m_agg = AdvancedForecastingModel("global_aggregate")
    m_agg.fit(global_engineered)
    models['aggregate'] = m_agg
    feature_importances['aggregate'] = m_agg.feature_importances
    history['last_30d_avg_spend']['aggregate'] = last_30d_df['spend'].sum() / 30.0
    
    # Save state
    pipeline = {
        'models': models,
        'feature_importances': feature_importances,
        'seasonality': {
            'weekday_factors': weekday_factors,
            'month_factors': month_factors
        },
        'history': history,
        'report': report,
        'max_date': max_date
    }
    
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    with open(output_model_path, 'wb') as f:
        pickle.dump(pipeline, f)
        
    print(f"Pipeline trained successfully with Advanced ML models at {output_model_path}")
    return pipeline

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_directory = os.environ.get("DATA_DIR", os.path.join(base_dir, "dataset"))
    model_pickle_path = os.environ.get("MODEL_PATH", os.path.join(base_dir, "pickle", "model.pkl"))
    train_forecasting_pipeline(data_directory, model_pickle_path)
