import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from preprocess import load_and_preprocess_all
from predict import generate_forecasts

def optimization_objective(x, pipeline, clean_df, H):
    """
    Objective function to minimize: negative predicted blended revenue.
    """
    budgets_dict = {
        'google': x[0],
        'meta': x[1],
        'bing': x[2]
    }
    
    # Generate forecasts for period H (optimized level to run 100x faster)
    forecast_df = generate_forecasts(pipeline, clean_df, budgets_dict, periods=[H], target_level='aggregate')
    
    # Extract blended expected revenue
    blended_row = forecast_df[
        (forecast_df['forecast_period'] == H) & 
        (forecast_df['level'] == 'aggregate') & 
        (forecast_df['target_name'] == 'blended')
    ]
    
    if not blended_row.empty:
        # SciPy minimizes, so we return negative revenue
        return -float(blended_row['expected_revenue'].iloc[0])
    return 0.0

def optimize_channel_budgets(pipeline, clean_df, H, total_budget):
    """
    Calculates the optimal budget distribution across Google, Meta, and Bing Ads
    to maximize expected blended revenue under a total budget constraint.
    """
    channels = ['google', 'meta', 'bing']
    history = pipeline['history']
    
    # 1. Prepare initial guess (shares of last 30d spend)
    x0 = []
    bounds = []
    for chan in channels:
        avg_daily = history['last_30d_avg_spend'].get(f"channel_{chan}", 0.0)
        # Scaled to current period H
        x0.append(avg_daily * H)
        # Max bound: cap at 3x historical spend to avoid extreme model extrapolation
        max_limit = max(total_budget, avg_daily * H * 3.0)
        bounds.append((0.0, max_limit))
        
    x0_sum = sum(x0)
    if x0_sum == 0:
        x0 = [total_budget / 3.0] * 3
    else:
        # Scale to match total budget constraint
        scale = total_budget / x0_sum
        x0 = [x * scale for x in x0]
        
    # Constraint: sum(x) <= total_budget
    # Written as total_budget - sum(x) >= 0 in SciPy (ineq constraint)
    constraint = {'type': 'ineq', 'fun': lambda x: total_budget - np.sum(x)}
    
    try:
        res = minimize(
            optimization_objective,
            x0,
            args=(pipeline, clean_df, H),
            method='SLSQP',
            bounds=bounds,
            constraints=constraint,
            options={'maxiter': 30, 'ftol': 1e-3}
        )
        
        # Clip negative results to 0 and re-normalize to exactly match constraint
        optimized_vals = np.clip(res.x, 0.0, None)
        opt_sum = sum(optimized_vals)
        if opt_sum > 0:
            optimized_vals = (optimized_vals / opt_sum) * total_budget
            
        opt_budgets = {chan: float(val) for chan, val in zip(channels, optimized_vals)}
        return opt_budgets
    except Exception as e:
        print(f"Optimization error: {e}. Falling back to baseline shares.")
        # Fallback to initial guess shares
        shares = [x / (x0_sum + 1e-8) for x in x0]
        return {chan: float(share * total_budget) for chan, share in zip(channels, shares)}

if __name__ == "__main__":
    # Test optimizer locally
    import pickle
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.environ.get("MODEL_PATH", os.path.join(base_dir, "pickle", "model.pkl"))
    dataset_dir = os.environ.get("DATA_DIR", os.path.join(base_dir, "data"))

    with open(model_path, 'rb') as f:
        pl = pickle.load(f)
    df, _ = load_and_preprocess_all(dataset_dir)
    
    print("Running optimization test for 30 days period, total budget $50,000...")
    res = optimize_channel_budgets(pl, df, 30, 50000.0)
    print("Optimized budget allocation:")
    print(res)
    print("Sum:", sum(res.values()))
