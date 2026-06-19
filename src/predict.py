import os
import pickle
import argparse
import json
import pandas as pd
import numpy as np
from preprocess import load_and_preprocess_all, get_holiday_flags
from models import AdvancedForecastingModel, SpendRevenueModel

def simulate_bounds(base_daily_rev, residuals, total_spend, periods=30, num_simulations=1000):
    """
    Performs block bootstrap simulation on residuals to calculate P10 and P90 bounds
    for both Revenue and ROAS using vectorized NumPy calculations.
    """
    if len(residuals) == 0:
        residuals = np.array([0.0])
        
    n_residuals = len(residuals)
    base_log_revs = np.log(base_daily_rev + 1.0) # shape: (periods,)
    
    if n_residuals > periods:
        start_indices = np.random.randint(0, n_residuals - periods, size=num_simulations)
        indices = start_indices[:, None] + np.arange(periods)
        block_residuals = residuals[indices] # shape: (num_simulations, periods)
    else:
        idx = np.random.randint(0, n_residuals, size=(num_simulations, periods))
        block_residuals = residuals[idx]
        
    sim_log_rev = base_log_revs + block_residuals # shape: (num_simulations, periods)
    sim_rev = np.clip(np.exp(sim_log_rev) - 1.0, 0.0, None)
    simulated_revenues = sim_rev.sum(axis=1) # shape: (num_simulations,)
    
    p10_rev = np.percentile(simulated_revenues, 10)
    p90_rev = np.percentile(simulated_revenues, 90)
    mean_rev = simulated_revenues.mean()
    
    if total_spend > 0:
        simulated_roas = simulated_revenues / total_spend
        p10_roas = np.percentile(simulated_roas, 10)
        p90_roas = np.percentile(simulated_roas, 90)
        mean_roas = mean_rev / total_spend
    else:
        p10_roas = 0.0
        p90_roas = 0.0
        mean_roas = 0.0
        
    return mean_rev, p10_rev, p90_rev, mean_roas, p10_roas, p90_roas

def recursive_forecast(model, daily_spend, H, seed_df, max_date, s_multipliers, holiday_flags):
    """
    Projects daily revenue for the next H days from a constant daily spend rate.
    The serving model is a log-linear spend-revenue curve (see models.py), which
    depends only on spend — no lagged/recursive features — so the whole horizon
    is computed in a single vectorized call instead of a day-by-day loop.
    """
    base_pred = model.predict({'spend': daily_spend})
    return np.full(H, base_pred) * s_multipliers

def generate_forecasts(pipeline, clean_df, budget_override=None, periods=None, target_level=None):
    """
    Generates aggregate probabilistic forecasts.
    Uses recursive advanced ML forecasting with walk-forward validation parameters.
    periods: list of periods to forecast, e.g. [30, 60, 90] (defaults to [30, 60, 90])
    target_level: optional level name ('campaign', 'campaign_type', 'channel', 'aggregate') to filter computation and run 100x faster during optimizations.
    """
    models = pipeline['models']
    seasonality = pipeline['seasonality']
    history = pipeline['history']
    max_date = clean_df['date'].max()
    weekday_factors = seasonality['weekday_factors']
    month_factors = seasonality['month_factors']
    
    # Pre-group clean_df by campaign_id, campaign_type, channel for O(1) lookup
    camp_dfs = {}
    for cid, group in clean_df.groupby('campaign_id'):
        camp_dfs[cid] = group.sort_values(by='date').tail(30)
        
    type_daily_dfs = {}
    for (channel, ctype), group in clean_df.groupby(['channel', 'campaign_type']):
        type_key = f"{channel}_{ctype}"
        type_daily_dfs[type_key] = group.groupby('date')[['spend', 'revenue', 'clicks', 'impressions', 'conversions']].sum().reset_index().tail(30)
        
    chan_daily_dfs = {}
    for channel, group in clean_df.groupby('channel'):
        chan_daily_dfs[channel] = group.groupby('date')[['spend', 'revenue', 'clicks', 'impressions', 'conversions']].sum().reset_index().tail(30)
        
    agg_daily = clean_df.groupby('date')[['spend', 'revenue', 'clicks', 'impressions', 'conversions']].sum().reset_index().tail(30)
    
    results = []
    periods = periods or [30, 60, 90]
    
    for H in periods:
        future_dates = pd.date_range(start=max_date + pd.Timedelta(days=1), periods=H)
        future_weekdays = future_dates.weekday + 1
        future_months = future_dates.month
        
        s_multipliers = np.array([
            weekday_factors[w] * month_factors[m] for w, m in zip(future_weekdays, future_months)
        ])
        
        holiday_flags = get_holiday_flags(future_dates)
        
        # --- 1. CAMPAIGN LEVEL FORECASTS ---
        if target_level is None or target_level == 'campaign':
            for camp_id, meta in history['campaign_metadata'].items():
                camp_name = meta['name']
                ctype = meta['type']
                channel = meta['channel']
                
                daily_spend = 0.0
                if budget_override and camp_id in budget_override:
                    daily_spend = float(budget_override[camp_id]) / H
                elif budget_override and camp_name in budget_override:
                    daily_spend = float(budget_override[camp_name]) / H
                else:
                    daily_spend = history['last_30d_avg_spend'].get(f"camp_{camp_id}", 0.0)
                    
                total_spend = daily_spend * H
                
                camp_df = camp_dfs.get(camp_id, pd.DataFrame())
                
                camp_model = models['campaign'].get(camp_id)
                if camp_model and camp_model.fitted:
                    base_daily_rev = recursive_forecast(camp_model, daily_spend, H, camp_df, max_date, s_multipliers, holiday_flags)
                    resids = camp_model.residuals
                else:
                    type_key = f"{channel}_{ctype}"
                    type_model = models['campaign_type'].get(type_key)
                    share = history['campaign_shares'].get(camp_id, 0.0)
                    if type_model and type_model.fitted:
                        type_daily = type_daily_dfs.get(type_key, pd.DataFrame())
                        base_daily_rev = recursive_forecast(type_model, daily_spend / (share + 1e-8), H, type_daily, max_date, s_multipliers, holiday_flags) * share
                        resids = type_model.residuals * share
                    else:
                        base_daily_rev = np.zeros(H)
                        resids = np.array([0.0])
                        
                mean_rev, p10_rev, p90_rev, mean_roas, p10_roas, p90_roas = simulate_bounds(
                    base_daily_rev, resids, total_spend, periods=H
                )
                
                results.append({
                    'forecast_period': H,
                    'level': 'campaign',
                    'target_name': camp_name,
                    'spend': total_spend,
                    'expected_revenue': mean_rev,
                    'revenue_p10': p10_rev,
                    'revenue_p90': p90_rev,
                    'expected_roas': mean_roas,
                    'roas_p10': p10_roas,
                    'roas_p90': p90_roas
                })
            
        # --- 2. CAMPAIGN TYPE LEVEL FORECASTS ---
        if target_level is None or target_level == 'campaign_type':
            all_types = set()
            for key in models['campaign_type'].keys():
                channel_name, type_name = key.split('_', 1)
                all_types.add((channel_name, type_name))
                
            for channel, ctype in all_types:
                type_key = f"{channel}_{ctype}"
                
                daily_spend = 0.0
                if budget_override and type_key in budget_override:
                    daily_spend = float(budget_override[type_key]) / H
                elif budget_override and ctype in budget_override:
                    daily_spend = float(budget_override[ctype]) / H
                else:
                    camp_sum = 0.0
                    has_override = False
                    for camp_id, meta in history['campaign_metadata'].items():
                        if meta['type'] == ctype and meta['channel'] == channel:
                            if budget_override and (camp_id in budget_override or meta['name'] in budget_override):
                                has_override = True
                                val = budget_override[camp_id] if camp_id in budget_override else budget_override[meta['name']]
                                camp_sum += float(val) / H
                    if has_override:
                        daily_spend = camp_sum
                    else:
                        daily_spend = history['last_30d_avg_spend'].get(f"type_{type_key}", 0.0)
                        
                total_spend = daily_spend * H
                
                type_daily = type_daily_dfs.get(type_key, pd.DataFrame())
                
                type_model = models['campaign_type'].get(type_key)
                if type_model and type_model.fitted:
                    base_daily_rev = recursive_forecast(type_model, daily_spend, H, type_daily, max_date, s_multipliers, holiday_flags)
                    resids = type_model.residuals
                else:
                    chan_model = models['channel'].get(channel)
                    share = history['type_shares'].get(type_key, 0.0)
                    if chan_model and chan_model.fitted:
                        chan_daily = chan_daily_dfs.get(channel, pd.DataFrame())
                        base_daily_rev = recursive_forecast(chan_model, daily_spend / (share + 1e-8), H, chan_daily, max_date, s_multipliers, holiday_flags) * share
                        resids = chan_model.residuals * share
                    else:
                        base_daily_rev = np.zeros(H)
                        resids = np.array([0.0])
                        
                mean_rev, p10_rev, p90_rev, mean_roas, p10_roas, p90_roas = simulate_bounds(
                    base_daily_rev, resids, total_spend, periods=H
                )
                
                results.append({
                    'forecast_period': H,
                    'level': 'campaign_type',
                    'target_name': type_key,
                    'spend': total_spend,
                    'expected_revenue': mean_rev,
                    'revenue_p10': p10_rev,
                    'revenue_p90': p90_rev,
                    'expected_roas': mean_roas,
                    'roas_p10': p10_roas,
                    'roas_p90': p90_roas
                })
            
        # --- 3. CHANNEL LEVEL FORECASTS ---
        if target_level is None or target_level == 'channel':
            for channel in ['google', 'meta', 'bing']:
                daily_spend = 0.0
                if budget_override and channel in budget_override:
                    daily_spend = float(budget_override[channel]) / H
                else:
                    type_sum = 0.0
                    has_override = False
                    for key in models['campaign_type'].keys():
                        c_name, t_name = key.split('_', 1)
                        if c_name == channel:
                            if budget_override and (key in budget_override or t_name in budget_override):
                                has_override = True
                                val = budget_override[key] if key in budget_override else budget_override[t_name]
                                type_sum += float(val) / H
                    camp_sum = 0.0
                    for camp_id, meta in history['campaign_metadata'].items():
                        if meta['channel'] == channel:
                            if budget_override and (camp_id in budget_override or meta['name'] in budget_override):
                                has_override = True
                                val = budget_override[camp_id] if camp_id in budget_override else budget_override[meta['name']]
                                camp_sum += float(val) / H
                                
                    if has_override:
                        daily_spend = camp_sum if camp_sum > 0 else type_sum
                    else:
                        daily_spend = history['last_30d_avg_spend'].get(f"channel_{channel}", 0.0)
                        
                total_spend = daily_spend * H
                
                chan_daily = chan_daily_dfs.get(channel, pd.DataFrame())
                
                chan_model = models['channel'].get(channel)
                if chan_model and chan_model.fitted:
                    base_daily_rev = recursive_forecast(chan_model, daily_spend, H, chan_daily, max_date, s_multipliers, holiday_flags)
                    resids = chan_model.residuals
                else:
                    agg_model = models['aggregate']
                    share = history['channel_shares'].get(channel, 0.0)
                    if agg_model and agg_model.fitted:
                        base_daily_rev = recursive_forecast(agg_model, daily_spend / (share + 1e-8), H, agg_daily, max_date, s_multipliers, holiday_flags) * share
                        resids = agg_model.residuals * share
                    else:
                        base_daily_rev = np.zeros(H)
                        resids = np.array([0.0])
                        
                mean_rev, p10_rev, p90_rev, mean_roas, p10_roas, p90_roas = simulate_bounds(
                    base_daily_rev, resids, total_spend, periods=H
                )
                
                results.append({
                    'forecast_period': H,
                    'level': 'channel',
                    'target_name': channel,
                    'spend': total_spend,
                    'expected_revenue': mean_rev,
                    'revenue_p10': p10_rev,
                    'revenue_p90': p90_rev,
                    'expected_roas': mean_roas,
                    'roas_p10': p10_roas,
                    'roas_p90': p90_roas
                })
            
        # --- 4. BLENDED / AGGREGATE LEVEL FORECASTS ---
        if target_level is None or target_level == 'aggregate':
            daily_spend = 0.0
            if budget_override and 'blended' in budget_override:
                daily_spend = float(budget_override['blended']) / H
            elif budget_override and 'total' in budget_override:
                daily_spend = float(budget_override['total']) / H
            else:
                chan_sum = 0.0
                has_override = False
                for channel in ['google', 'meta', 'bing']:
                    if budget_override and channel in budget_override:
                        has_override = True
                        chan_sum += float(budget_override[channel]) / H
                if has_override:
                    daily_spend = chan_sum
                else:
                    daily_spend = history['last_30d_avg_spend'].get('aggregate', 0.0)
                    
            total_spend = daily_spend * H
            
            agg_model = models['aggregate']
            if agg_model and agg_model.fitted:
                base_daily_rev = recursive_forecast(agg_model, daily_spend, H, agg_daily, max_date, s_multipliers, holiday_flags)
                resids = models['aggregate'].residuals
            else:
                base_daily_rev = np.zeros(H)
                resids = np.array([0.0])
                
            mean_rev, p10_rev, p90_rev, mean_roas, p10_roas, p90_roas = simulate_bounds(
                base_daily_rev, resids, total_spend, periods=H
            )
            
            results.append({
                'forecast_period': H,
                'level': 'aggregate',
                'target_name': 'blended',
                'spend': total_spend,
                'expected_revenue': mean_rev,
                'revenue_p10': p10_rev,
                'revenue_p90': p90_rev,
                'expected_roas': mean_roas,
                'roas_p10': p10_roas,
                'roas_p90': p90_roas
            })
        
    return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description="AIgnition Revenue and ROAS Forecasting Utility")
    parser.add_argument("--data-dir", default="./data", help="Directory containing the input csv files")
    parser.add_argument("--model", default="./pickle/model.pkl", help="Path to the pickled model")
    parser.add_argument("--output", default="./output/predictions.csv", help="Where to write predictions")
    parser.add_argument("--budget-json", default=None, help="Optional JSON string of future budgets (key: target name, value: total budget)")
    
    args = parser.parse_args()
    
    print(f"Loading and preprocessing data from {args.data_dir}...")
    clean_df, report = load_and_preprocess_all(args.data_dir)
    
    print(f"Loading model from {args.model}...")
    with open(args.model, 'rb') as f:
        pipeline = pickle.load(f)
        
    budget_override = None
    if args.budget_json:
        try:
            budget_override = json.loads(args.budget_json)
            print("Loaded budget overrides:", budget_override)
        except Exception as e:
            print(f"Error parsing budget json: {e}")
            
    print("Generating probabilistic forecasts...")
    forecast_df = generate_forecasts(pipeline, clean_df, budget_override)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    forecast_df.to_csv(args.output, index=False)
    print(f"Done. Predictions written to {args.output}")

if __name__ == "__main__":
    main()
