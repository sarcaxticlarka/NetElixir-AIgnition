import os
import json
import requests
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def generate_rule_based_insights(report, forecast_summary):
    """
    Fallback rule-based insights generator if Groq API fails.
    """
    insights = []
    
    # 1. Performance Overview
    insights.append("### Blended Performance Insights (Rule-Based Fallback)")
    insights.append(f"- **Data Coverage**: Evaluated marketing campaign records from {report['date_range']}.")
    insights.append(f"- **Campaign Diversity**: Monitored {report['campaigns_count']} campaigns across {len(report['channels'])} channels.")
    
    # 2. Channel Analysis
    google_roas = float(forecast_summary.get('google_roas_30d', forecast_summary.get('google_roas', 0.0)))
    meta_roas = float(forecast_summary.get('meta_roas_30d', forecast_summary.get('meta_roas', 0.0)))
    bing_roas = float(forecast_summary.get('bing_roas_30d', forecast_summary.get('bing_roas', 0.0)))
    
    insights.append("\n### Channel Contribution and ROI Analysis")
    if google_roas > 0:
        insights.append(f"- **Google Ads**: Historically delivered strong volume. Projected ROAS: {google_roas:.2f}x. Recommended to maintain core search campaigns.")
    if meta_roas > 0:
        insights.append(f"- **Meta Ads**: Demonstrated high efficiency. Projected ROAS: {meta_roas:.2f}x. Suitable for scaling lookalike audience campaigns.")
    if bing_roas > 0:
        insights.append(f"- **Bing Ads**: Provides complementary search volume. Projected ROAS: {bing_roas:.2f}x. Good for high-intent capturing at lower CPC.")

    # 3. Anomaly interpretation
    if report.get('anomalies'):
        insights.append("\n### Detected Anomalies & Data Explanations")
        for anomaly in report['anomalies']:
            insights.append(f"- **{anomaly['type'].replace('_', ' ').title()}**: {anomaly['description']}")
            
    # 4. Strategic recommendations
    insights.append("\n### Operational Risks & Recommendations")
    insights.append("- **Budget Optimization**: Consider shifts from lower ROAS channels to higher performing ones (e.g. Meta Ads based on historical signals).")
    insights.append("- **Data Completeness Alert**: Ensure consistent tracking pixel configurations as some campaigns have missing daily budget bounds.")
    
    return "\n".join(insights)

def generate_ai_insights(report, forecast_summary, budget_details=None):
    """
    Generates AI-assisted causal summaries, anomaly explanations, and operational recommendations.
    Uses Groq API.
    """
    if not GROQ_API_KEY:
        print("Groq API key not configured. Falling back to rule-based summaries.")
        return generate_rule_based_insights(report, forecast_summary)
        
    prompt = f"""
    You are an expert e-commerce data scientist and marketing strategist. 
    Analyze the following marketing data reports and generate a detailed, premium, professional causal summary.
    
    === Data Consistency & Preprocessing Report ===
    {json.dumps(report, indent=2)}
    
    === Future Forecast Summary (30/60/90 Days expected averages) ===
    {json.dumps(forecast_summary, indent=2)}
    
    === Budget Context ===
    {json.dumps(budget_details, indent=2) if budget_details else "Standard default historical average spend."}
    
    Please provide:
    1. **Blended Performance Insights**: Synthesize Google Ads, Meta Ads, and Bing Ads historical outputs.
    2. **Causal Analysis**: Explain *why* certain channels are driving performance or where diminishing returns are visible.
    3. **Anomaly & Outlier Interpretation**: Analyze the outliers detected (e.g., high spend/revenue spikes) and explain what might have caused them (seasonality, holiday spikes, tracking errors).
    4. **Operational Risk Assessment & Recommendations**: Outline risks for the agency and concrete budget reallocation recommendations to maximize ROAS.
    
    Format the response with elegant Markdown headers, bullet points, and tables where appropriate. Keep it professional, data-backed, and direct.
    """
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    # Try using llama-3.3-70b-versatile, or fallback to llama-3.1-8b-instant
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        if response.status_code == 200:
            res_json = response.json()
            return res_json["choices"][0]["message"]["content"]
        else:
            # Try fallback model if there's a model availability issue
            print(f"Groq API returned status {response.status_code}. Trying fallback model...")
            payload["model"] = "llama-3.1-8b-instant"
            response = requests.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code == 200:
                res_json = response.json()
                return res_json["choices"][0]["message"]["content"]
            else:
                print(f"Groq API request failed with status code {response.status_code}: {response.text}")
                return generate_rule_based_insights(report, forecast_summary)
    except Exception as e:
        print(f"Groq generation error: {e}. Falling back to rule-based.")
        return generate_rule_based_insights(report, forecast_summary)

if __name__ == "__main__":
    # Test local execution
    sample_report = {
        "date_range": "2024-01-01 to 2026-06-05",
        "campaigns_count": 136,
        "channels": ["google", "meta", "bing"],
        "anomalies": [{"type": "high_spend_outliers", "description": "Found 80 rows with high spend spikes"}]
    }
    sample_forecast = {
        "google_roas": 4.76,
        "meta_roas": 8.44,
        "bing_roas": 4.36,
        "blended_revenue_30d": 400828.0
    }
    text = generate_ai_insights(sample_report, sample_forecast)
    print("\n=== Resulting Summary ===\n")
    print(text)
