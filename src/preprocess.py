import os
import glob
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

def find_dataset_files(data_dir):
    """
    Finds the files for Google, Meta, and Bing Ads.
    Matches files containing 'google', 'meta', and 'bing' / 'microsoft' / 'msads' (case-insensitive).
    """
    all_files = glob.glob(os.path.join(data_dir, "*"))
    google_file = None
    meta_file = None
    bing_file = None
    
    for f in all_files:
        basename_lower = os.path.basename(f).lower()
        if not f.endswith(".csv"):
            continue
        if "google" in basename_lower:
            google_file = f
        elif "meta" in basename_lower:
            meta_file = f
        elif "bing" in basename_lower or "microsoft" in basename_lower or "msads" in basename_lower:
            bing_file = f
            
    return google_file, meta_file, bing_file

def categorize_meta_campaign_type(campaign_name):
    """
    Categorize campaign types for Meta Ads based on keywords in campaign_name.
    """
    if not campaign_name or not isinstance(campaign_name, str):
        return "Social_Generic"
    
    name_lower = campaign_name.lower()
    if "pmax" in name_lower or "advantage" in name_lower or "adv_plus" in name_lower:
        return "Social_PMax"
    elif "brand" in name_lower:
        return "Social_Brand"
    elif "prospecting" in name_lower or "prosp" in name_lower:
        return "Social_Prospecting"
    elif "retargeting" in name_lower or "rtg" in name_lower or "remarketing" in name_lower:
        return "Social_Retargeting"
    elif "dpa" in name_lower:
        return "Social_DPA"
    else:
        return "Social_Generic"

def preprocess_google_ads(file_path):
    """
    Preprocess Google Ads data.
    """
    df = pd.read_csv(file_path)
    
    if df.empty:
        raise ValueError("Google Ads file is empty.")
    
    df = df.rename(columns={
        'segments_date': 'date',
        'campaign_id': 'campaign_id',
        'campaign_name': 'campaign_name',
        'metrics_clicks': 'clicks',
        'metrics_conversions': 'conversions',
        'metrics_cost_micros': 'spend_micros',
        'metrics_impressions': 'impressions',
        'metrics_conversions_value': 'revenue',
        'campaign_advertising_channel_type': 'campaign_type',
        'campaign_budget_amount': 'daily_budget'
    })
    
    df['date'] = pd.to_datetime(df['date'])
    df['campaign_id'] = df['campaign_id'].astype(str)
    df['spend'] = df['spend_micros'].astype(float) / 1000000.0
    df['revenue'] = df['revenue'].astype(float)
    df['clicks'] = df['clicks'].astype(float)
    df['impressions'] = df['impressions'].astype(float)
    df['conversions'] = df['conversions'].astype(float)
    df['daily_budget'] = df['daily_budget'].astype(float)
    df['channel'] = 'google'
    
    return df[['date', 'channel', 'campaign_id', 'campaign_name', 'campaign_type', 'spend', 'revenue', 'clicks', 'impressions', 'conversions', 'daily_budget']]

def preprocess_bing_ads(file_path):
    """
    Preprocess Bing Ads data.
    """
    df = pd.read_csv(file_path)
    
    if df.empty:
        raise ValueError("Bing Ads file is empty.")
        
    df = df.rename(columns={
        'TimePeriod': 'date',
        'CampaignId': 'campaign_id',
        'CampaignName': 'campaign_name',
        'Spend': 'spend',
        'Revenue': 'revenue',
        'Clicks': 'clicks',
        'Impressions': 'impressions',
        'Conversions': 'conversions',
        'CampaignType': 'campaign_type',
        'DailyBudget': 'daily_budget'
    })
    
    df['date'] = pd.to_datetime(df['date'])
    df['campaign_id'] = df['campaign_id'].astype(str)
    df['spend'] = df['spend'].astype(float)
    df['revenue'] = df['revenue'].astype(float)
    df['clicks'] = df['clicks'].astype(float)
    df['impressions'] = df['impressions'].astype(float)
    df['conversions'] = df['conversions'].astype(float)
    df['daily_budget'] = df['daily_budget'].astype(float)
    df['channel'] = 'bing'
    
    return df[['date', 'channel', 'campaign_id', 'campaign_name', 'campaign_type', 'spend', 'revenue', 'clicks', 'impressions', 'conversions', 'daily_budget']]

def preprocess_meta_ads(file_path):
    """
    Preprocess Meta Ads data.
    """
    df = pd.read_csv(file_path)
    
    if df.empty:
        raise ValueError("Meta Ads file is empty.")
        
    df = df.rename(columns={
        'date_start': 'date',
        'campaign_id': 'campaign_id',
        'campaign_name': 'campaign_name',
        'spend': 'spend',
        'conversion': 'revenue',
        'clicks': 'clicks',
        'impressions': 'impressions',
        'daily_budget': 'daily_budget'
    })
    
    df['date'] = pd.to_datetime(df['date'])
    df['campaign_id'] = df['campaign_id'].astype(str)
    df['spend'] = df['spend'].astype(float)
    df['revenue'] = df['revenue'].astype(float)
    df['clicks'] = df['clicks'].astype(float)
    df['impressions'] = df['impressions'].astype(float)
    df['conversions'] = df['clicks'] * 0.025
    
    df['daily_budget'] = pd.to_numeric(df['daily_budget'], errors='coerce').fillna(0.0)
    df['channel'] = 'meta'
    
    df['campaign_type'] = df['campaign_name'].apply(categorize_meta_campaign_type)
    
    return df[['date', 'channel', 'campaign_id', 'campaign_name', 'campaign_type', 'spend', 'revenue', 'clicks', 'impressions', 'conversions', 'daily_budget']]

def get_holiday_flags(dates):
    """
    Calculates binary US retail holiday period flags.
    Thanksgiving through Cyber Monday, Christmas peak (Dec 20-26), and New Year.
    """
    flags = []
    for d in dates:
        year = d.year
        # Thanksgiving (4th Thursday in Nov)
        first_nov = pd.Timestamp(year, 11, 1)
        w = first_nov.weekday()
        days_to_first_thurs = (3 - w) % 7
        thanksgiving = pd.Timestamp(year, 11, 1 + days_to_first_thurs + 21)
        
        black_friday = thanksgiving + pd.Timedelta(days=1)
        cyber_monday = thanksgiving + pd.Timedelta(days=4)
        
        is_holiday = 0
        if thanksgiving <= d <= cyber_monday:
            is_holiday = 1
        elif pd.Timestamp(year, 12, 20) <= d <= pd.Timestamp(year, 12, 26):
            is_holiday = 1
        elif pd.Timestamp(year, 12, 31) <= d or d <= pd.Timestamp(year, 1, 2):
            is_holiday = 1
            
        flags.append(is_holiday)
    return np.array(flags)

def engineer_features(df):
    """
    Engineers advanced time-series lags and efficiency ratios for Gradient Boosting.
    """
    df = df.copy()
    # Sort to compute lags accurately within each campaign
    df = df.sort_values(by=['campaign_id', 'date']).reset_index(drop=True)
    
    # 7-day, 14-day, 30-day Spend Lags
    df['spend_lag_7'] = df.groupby('campaign_id')['spend'].shift(7).fillna(0.0)
    df['spend_lag_14'] = df.groupby('campaign_id')['spend'].shift(14).fillna(0.0)
    df['spend_lag_30'] = df.groupby('campaign_id')['spend'].shift(30).fillna(0.0)
    
    # Revenue Lags
    df['revenue_lag_7'] = df.groupby('campaign_id')['revenue'].shift(7).fillna(0.0)
    df['revenue_lag_30'] = df.groupby('campaign_id')['revenue'].shift(30).fillna(0.0)
    
    # ROAS Lag
    df['roas_lag_7'] = (df['revenue_lag_7'] / (df['spend_lag_7'] + 1e-5)).fillna(0.0)
    
    # Efficiency metrics
    df['ctr'] = df['clicks'] / (df['impressions'] + 1e-5)
    df['cpc'] = df['spend'] / (df['clicks'] + 1e-5)
    df['conversion_rate'] = df['conversions'] / (df['clicks'] + 1e-5)
    
    # Weekday and month
    df['weekday'] = df['date'].dt.weekday + 1
    df['month'] = df['date'].dt.month
    
    # Holiday flags
    df['holiday_flag'] = get_holiday_flags(df['date'])
    
    # Sort back by date
    df = df.sort_values(by='date').reset_index(drop=True)
    return df

def validate_campaign_consistency(df):
    """
    Validates campaign details consistency, gaps, outliers, and duplicates.
    Runs an Isolation Forest model to detect multivariate tracking/spend anomalies.
    """
    report = {
        'total_records': len(df),
        'date_range': f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}",
        'channels': list(df['channel'].unique()),
        'campaigns_count': df['campaign_id'].nunique(),
        'campaign_types_count': df['campaign_type'].nunique(),
        'duplicate_checks': {
            'duplicate_count': int(df.duplicated(subset=['date', 'channel', 'campaign_id']).sum()),
        },
        'null_checks': df.isnull().sum().to_dict(),
        'negative_metrics': {
            'negative_spend_rows': int((df['spend'] < 0).sum()),
            'negative_revenue_rows': int((df['revenue'] < 0).sum())
        },
        'anomalies': []
    }
    
    # Outliers: check if any spend or revenue is 5x standard deviation above mean
    for col in ['spend', 'revenue']:
        mean_val = df[col].mean()
        std_val = df[col].std()
        outliers = df[df[col] > mean_val + 5 * std_val]
        if not outliers.empty:
            report['anomalies'].append({
                'type': f'high_{col}_outliers',
                'description': f"Found {len(outliers)} rows with {col} exceeding 5x standard deviations.",
                'count': len(outliers)
            })
            
    # Duplicate aggregation: if duplicates exist, aggregate them to avoid time-series breaks
    if report['duplicate_checks']['duplicate_count'] > 0:
        df = df.groupby(['date', 'channel', 'campaign_id']).agg({
            'campaign_name': 'first',
            'campaign_type': 'first',
            'spend': 'sum',
            'revenue': 'sum',
            'clicks': 'sum',
            'impressions': 'sum',
            'conversions': 'sum',
            'daily_budget': 'max'
        }).reset_index()
        report['anomalies'].append({
            'type': 'duplicate_aggregation',
            'description': f"Aggregated {report['duplicate_checks']['duplicate_count']} duplicate records."
        })
        
    # Fit Isolation Forest for Advanced Multivariable Anomaly Detection
    try:
        anom_df = df.copy()
        anom_df['ctr'] = anom_df['clicks'] / (anom_df['impressions'] + 1e-5)
        anom_df['cpc'] = anom_df['spend'] / (anom_df['clicks'] + 1e-5)
        anom_df['roas'] = anom_df['revenue'] / (anom_df['spend'] + 1e-5)
        
        features = anom_df[['spend', 'revenue', 'ctr', 'cpc', 'roas']].fillna(0.0)
        
        if len(features) > 100:
            iso = IsolationForest(contamination=0.003, random_state=42)
            anom_df['anomaly'] = iso.fit_predict(features)
            flagged = anom_df[anom_df['anomaly'] == -1]
            
            for _, row in flagged.head(10).iterrows():
                report['anomalies'].append({
                    'type': 'ml_metric_anomaly',
                    'description': f"Campaign '{row['campaign_name']}' on {row['date'].strftime('%Y-%m-%d')} flagged by Isolation Forest: Spend ${row['spend']:.2f}, Revenue ${row['revenue']:.2f}, ROAS {row['roas']:.2f}x, CTR {row['ctr']*100:.2f}%."
                })
    except Exception as e:
        print(f"Error in Isolation Forest Anomaly Detection: {e}")
        
    return df, report

def load_and_preprocess_all(data_dir):
    """
    Main preprocessing pipeline.
    Loads Google, Meta, and Bing CSV files, processes them, validates them, and returns a unified DataFrame.
    """
    google_file, meta_file, bing_file = find_dataset_files(data_dir)
    
    dfs = []
    if google_file:
        dfs.append(preprocess_google_ads(google_file))
    if bing_file:
        dfs.append(preprocess_bing_ads(bing_file))
    if meta_file:
        dfs.append(preprocess_meta_ads(meta_file))
        
    if not dfs:
        raise FileNotFoundError(f"No valid CSV files found in {data_dir} for google, bing, or meta ads.")
        
    unified_df = pd.concat(dfs, ignore_index=True)
    unified_df = unified_df.sort_values(by='date').reset_index(drop=True)
    clean_df, report = validate_campaign_consistency(unified_df)
    
    # Engineer Lags and Holiday features
    engineered_df = engineer_features(clean_df)
    
    return engineered_df, report

if __name__ == "__main__":
    import json
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_directory = os.environ.get("DATA_DIR", os.path.join(base_dir, "data"))
    df, rep = load_and_preprocess_all(data_directory)
    print("Preprocessed Data shape with features:", df.shape)
    print("Report:")
    print(json.dumps(rep, indent=2))
