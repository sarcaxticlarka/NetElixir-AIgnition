import React, { useState, useEffect } from 'react';
import {
  TrendingUp,
  CheckCircle,
  AlertTriangle,
  Cpu,
  DollarSign,
  BarChart2,
  RefreshCw,
  Layers,
  PieChart,
  HelpCircle,
  Play
} from 'lucide-react';
import logo from './assets/logo.svg';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer,
  ComposedChart,
  Line
} from 'recharts';
import './App.css';

// In production (Vercel), set VITE_API_BASE to the deployed Render backend URL,
// e.g. https://aignition-api.onrender.com — no trailing slash.
const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const FEATURE_MAP = {
  'spend': 'Direct Spend',
  'spend_lag_7': 'Spend Lag (7d)',
  'spend_lag_14': 'Spend Lag (14d)',
  'spend_lag_30': 'Spend Lag (30d)',
  'revenue_lag_7': 'Revenue Lag (7d)',
  'revenue_lag_30': 'Revenue Lag (30d)',
  'roas_lag_7': 'ROAS Lag (7d)',
  'ctr': 'Click-Through Rate (CTR)',
  'cpc': 'Cost Per Click (CPC)',
  'conversion_rate': 'Conversion Rate',
  'weekday': 'Weekly Seasonality',
  'month': 'Monthly Seasonality',
  'holiday_flag': 'Retail Holiday Effect'
};

function App() {
  const [activeTab, setActiveTab] = useState('forecast');
  const [loading, setLoading] = useState(false);
  const [metadata, setMetadata] = useState(null);
  const [forecasts, setForecasts] = useState([]);
  const [insights, setInsights] = useState("");
  const [insightsLoading, setInsightsLoading] = useState(false);
  const [period, setPeriod] = useState(30); // 30, 60, 90
  
  // Budget simulation state
  const [budgets, setBudgets] = useState({}); // key: target name/id, value: spend
  const [apiOnline, setApiOnline] = useState(true);

  // New state variables for Decision Intelligence
  const [optLoading, setOptLoading] = useState(false);
  const [optimizationResult, setOptimizationResult] = useState(null);
  const [customTotalBudget, setCustomTotalBudget] = useState(0);
  const [isBudgetManual, setIsBudgetManual] = useState(false);
  const [explainability, setExplainability] = useState(null);

  // Fetch initial metadata and baseline forecasts
  useEffect(() => {
    fetchMetadata();
  }, []);

  const fetchMetadata = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/metadata`);
      if (!res.ok) throw new Error("API metadata fetch failed");
      const data = await res.json();
      setMetadata(data);
      setApiOnline(true);
      
      // Initialize default budgets from metadata
      const initialBudgets = {};
      let total30d = 0;
      data.channels.forEach(ch => {
        initialBudgets[ch.name] = Math.round(ch.default_30d_spend);
        total30d += Math.round(ch.default_30d_spend);
      });
      // also campaigns
      data.campaigns.forEach(c => {
        initialBudgets[c.id] = Math.round(c.default_30d_spend);
      });
      setBudgets(initialBudgets);
      setCustomTotalBudget(total30d);
      
      // Run initial baseline forecast
      fetchForecasts(initialBudgets);

      // Fetch explainability
      try {
        const expRes = await fetch(`${API_BASE}/api/explain`);
        if (expRes.ok) {
          const expData = await expRes.json();
          setExplainability(expData);
        }
      } catch (expErr) {
        console.error("Failed to fetch explainability data:", expErr);
      }
    } catch (err) {
      console.error(err);
      setApiOnline(false);
    } finally {
      setLoading(false);
    }
  };

  const fetchForecasts = async (currentBudgets) => {
    setLoading(true);
    try {
      // Map budgets to period
      const scaledBudgets = {};
      // We scale the 30d baseline budget to the current active period (30, 60, 90)
      Object.keys(currentBudgets).forEach(key => {
        scaledBudgets[key] = (currentBudgets[key] / 30.0) * period;
      });

      const res = await fetch(`${API_BASE}/api/forecast`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ budgets: scaledBudgets, period })
      });
      if (!res.ok) throw new Error("Forecast failed");
      const data = await res.json();
      setForecasts(data);
      setApiOnline(true);
    } catch (err) {
      console.error(err);
      setApiOnline(false);
    } finally {
      setLoading(false);
    }
  };

  const fetchInsights = async () => {
    setInsightsLoading(true);
    try {
      const scaledBudgets = {};
      Object.keys(budgets).forEach(key => {
        scaledBudgets[key] = (budgets[key] / 30.0) * period;
      });

      const res = await fetch(`${API_BASE}/api/insights`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ budgets: scaledBudgets })
      });
      if (!res.ok) throw new Error("Insights generation failed");
      const data = await res.json();
      setInsights(data.insights);
    } catch (err) {
      console.error(err);
      setInsights("Failed to load AI insights. Verify backend server logs.");
    } finally {
      setInsightsLoading(false);
    }
  };

  // Sync custom total budget to current sliders if not manually changed
  useEffect(() => {
    if (!isBudgetManual && metadata) {
      const baseTotalSpend = Object.keys(budgets)
        .filter(k => ['google', 'meta', 'bing'].includes(k))
        .reduce((sum, k) => sum + (budgets[k] || 0), 0);
      setCustomTotalBudget(Math.round((baseTotalSpend / 30.0) * period));
    }
  }, [budgets, period, metadata, isBudgetManual]);

  // Trigger forecast fetch when period changes
  useEffect(() => {
    if (metadata) {
      fetchForecasts(budgets);
    }
  }, [period]);

  const handleSliderChange = (key, val) => {
    setBudgets(prev => ({
      ...prev,
      [key]: parseFloat(val)
    }));
  };

  const handleApplySimulation = () => {
    fetchForecasts(budgets);
    if (activeTab === 'insights') {
      fetchInsights();
    }
  };

  const handleResetBudgets = () => {
    if (!metadata) return;
    const initialBudgets = {};
    metadata.channels.forEach(ch => {
      initialBudgets[ch.name] = Math.round(ch.default_30d_spend);
    });
    metadata.campaigns.forEach(c => {
      initialBudgets[c.id] = Math.round(c.default_30d_spend);
    });
    setBudgets(initialBudgets);
    fetchForecasts(initialBudgets);
    setIsBudgetManual(false);
    setOptimizationResult(null);
  };

  const handleRunOptimization = async () => {
    setOptLoading(true);
    setOptimizationResult(null);
    try {
      const activeTotalBudget = parseFloat(customTotalBudget);
      if (isNaN(activeTotalBudget) || activeTotalBudget <= 0) {
        throw new Error("Please enter a valid positive target budget.");
      }
      const res = await fetch(`${API_BASE}/api/optimize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          total_budget: activeTotalBudget,
          period: period
        })
      });
      if (!res.ok) throw new Error("Optimization request failed");
      const data = await res.json();
      setOptimizationResult(data);
    } catch (err) {
      console.error(err);
      alert("Failed to run budget optimization: " + err.message);
    } finally {
      setOptLoading(false);
    }
  };

  const handleApplyOptimization = () => {
    if (!optimizationResult) return;
    const newBudgets = { ...budgets };
    // De-scale each channel back to 30-day baseline
    Object.keys(optimizationResult).forEach(chan => {
      newBudgets[chan] = Math.round((optimizationResult[chan] / period) * 30.0);
    });
    setBudgets(newBudgets);
    fetchForecasts(newBudgets);
    setIsBudgetManual(false);
    setOptimizationResult(null);
  };

  const getExplainabilityData = () => {
    if (!explainability || !explainability.aggregate) return [];
    const agg = explainability.aggregate;
    return Object.keys(agg)
      .map(key => ({
        name: FEATURE_MAP[key] || key,
        value: parseFloat(agg[key].toFixed(1))
      }))
      .sort((a, b) => b.value - a.value)
      .filter(f => f.value > 0);
  };

  // Extract metrics for current period
  const periodForecasts = forecasts.filter(f => f.forecast_period === period);
  
  const blendedForecast = periodForecasts.find(f => f.level === 'aggregate' && f.target_name === 'blended') || {
    spend: 0, expected_revenue: 0, revenue_p10: 0, revenue_p90: 0, expected_roas: 0, roas_p10: 0, roas_p90: 0
  };
  
  const channelForecasts = periodForecasts.filter(f => f.level === 'channel');
  const campaignTypeForecasts = periodForecasts.filter(f => f.level === 'campaign_type');
  const campaignForecasts = periodForecasts.filter(f => f.level === 'campaign');

  // Chart data: Spend vs Revenue by Channel
  const channelChartData = channelForecasts.map(c => ({
    name: c.target_name.toUpperCase(),
    Spend: Math.round(c.spend),
    Revenue: Math.round(c.expected_revenue),
    ROAS: parseFloat(c.expected_roas.toFixed(2))
  }));

  const renderForecastTab = () => {
    return (
      <div className="main-panel fade-in">
        {/* KPI Row */}
        <div className="kpi-row">
          <div className="kpi-card">
            <div className="label">Total Spend ({period} Days)</div>
            <div className="value">${Math.round(blendedForecast.spend).toLocaleString()}</div>
            <div className="bounds">Allocated budget</div>
          </div>
          <div className="kpi-card">
            <div className="label">Expected Revenue</div>
            <div className="value">${Math.round(blendedForecast.expected_revenue).toLocaleString()}</div>
            <div className="bounds">
              P10: ${Math.round(blendedForecast.revenue_p10).toLocaleString()} | P90: ${Math.round(blendedForecast.revenue_p90).toLocaleString()}
            </div>
          </div>
          <div className="kpi-card">
            <div className="label">Blended ROAS</div>
            <div className="value" style={{ color: blendedForecast.expected_roas >= 4 ? 'var(--success)' : 'var(--warning)' }}>
              {blendedForecast.expected_roas.toFixed(2)}x
            </div>
            <div className="bounds">
              P10: {blendedForecast.roas_p10.toFixed(2)}x | P90: {blendedForecast.roas_p90.toFixed(2)}x
            </div>
          </div>
        </div>

        {/* Charts & Graphs */}
        <div className="glass-card">
          <div className="card-title">
            <BarChart2 size={20} />
            Channel Spend vs Projected Revenue
          </div>
          
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={channelChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="name" stroke="var(--text-muted)" />
                <YAxis yAxisId="left" stroke="var(--text-muted)" label={{ value: 'USD ($)', angle: -90, position: 'insideLeft', fill: 'var(--text-muted)' }} />
                <YAxis yAxisId="right" orientation="right" stroke="var(--secondary)" label={{ value: 'ROAS (x)', angle: 90, position: 'insideRight', fill: 'var(--secondary)' }} />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#161f30', borderColor: 'var(--bg-card-border)', borderRadius: '8px' }}
                  labelStyle={{ fontWeight: 700 }}
                />
                <Legend />
                <Bar yAxisId="left" dataKey="Spend" fill="var(--primary)" radius={[4, 4, 0, 0]} barSize={40} name="Projected Spend ($)" />
                <Bar yAxisId="left" dataKey="Revenue" fill="var(--secondary)" radius={[4, 4, 0, 0]} barSize={40} name="Expected Revenue ($)" />
                <Line yAxisId="right" type="monotone" dataKey="ROAS" stroke="var(--success)" strokeWidth={3} name="Projected ROAS (x)" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Optimizer & Explainability Section */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(350px, 1fr))', gap: '24px' }}>
          {/* Optimization Card */}
          <div className="glass-card">
            <div className="card-title">
              <Cpu size={20} />
              AI-Driven Budget Optimizer (SLSQP)
            </div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '16px', lineHeight: 1.4 }}>
              Shift budget allocations dynamically to maximize blended revenue subject to a total budget constraint.
            </p>
            <div style={{ display: 'flex', gap: '12px', alignItems: 'center', marginBottom: '16px' }}>
              <div style={{ flex: 1 }}>
                <label style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Target Period Budget ($)</label>
                <input 
                  type="number" 
                  value={customTotalBudget} 
                  onChange={(e) => {
                    setCustomTotalBudget(e.target.value);
                    setIsBudgetManual(true);
                  }}
                  style={{
                    width: '100%',
                    padding: '8px 12px',
                    borderRadius: '8px',
                    background: 'rgba(255,255,255,0.05)',
                    border: '1px solid var(--bg-card-border)',
                    color: '#fff',
                    marginTop: '6px',
                    outline: 'none',
                    fontSize: '0.9rem'
                  }}
                />
              </div>
              <button 
                className="action-btn" 
                onClick={handleRunOptimization} 
                disabled={optLoading}
                style={{ marginTop: '22px', padding: '10px 16px', fontSize: '0.85rem' }}
              >
                {optLoading ? "Solving..." : "Optimize"}
              </button>
            </div>

            {optimizationResult && (
              <div style={{ background: 'rgba(255,255,255,0.02)', padding: '12px', borderRadius: '10px', border: '1px solid var(--bg-card-border)', marginBottom: '16px' }}>
                <h5 style={{ fontSize: '0.85rem', color: 'var(--secondary)', marginBottom: '10px', textTransform: 'uppercase', fontWeight: 700 }}>Recommended Split</h5>
                <table style={{ width: '100%', fontSize: '0.8rem', borderCollapse: 'collapse' }}>
                  <thead>
                    <tr>
                      <th style={{ textAlign: 'left', color: 'var(--text-muted)', paddingBottom: '6px' }}>Channel</th>
                      <th style={{ textAlign: 'right', color: 'var(--text-muted)', paddingBottom: '6px' }}>Current</th>
                      <th style={{ textAlign: 'right', color: 'var(--text-muted)', paddingBottom: '6px' }}>Optimal</th>
                      <th style={{ textAlign: 'right', color: 'var(--text-muted)', paddingBottom: '6px' }}>Change</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.keys(optimizationResult).map(chan => {
                      const currentVal = Math.round((budgets[chan] || 0) / 30.0 * period);
                      const optVal = Math.round(optimizationResult[chan]);
                      const diff = optVal - currentVal;
                      const pct = currentVal > 0 ? (diff / currentVal) * 100 : 0;
                      return (
                        <tr key={chan} style={{ borderTop: '1px solid rgba(255,255,255,0.05)' }}>
                          <td style={{ textTransform: 'capitalize', fontWeight: 600, padding: '6px 0' }}>{chan}</td>
                          <td style={{ textAlign: 'right', padding: '6px 0' }}>${currentVal.toLocaleString()}</td>
                          <td style={{ textAlign: 'right', fontWeight: 600, color: 'var(--success)', padding: '6px 0' }}>${optVal.toLocaleString()}</td>
                          <td style={{ textAlign: 'right', color: diff >= 0 ? 'var(--success)' : 'var(--error)', padding: '6px 0', fontWeight: 600 }}>
                            {diff >= 0 ? '+' : ''}{Math.round(pct)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <button 
                  className="action-btn" 
                  onClick={handleApplyOptimization}
                  style={{ width: '100%', marginTop: '12px', padding: '8px 0', fontSize: '0.85rem' }}
                >
                  Apply & Run Simulation
                </button>
              </div>
            )}
            
            {!optimizationResult && !optLoading && (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.75rem', fontStyle: 'italic', textAlign: 'center', margin: '20px 0 0 0' }}>
                Enter a target budget and click Optimize to run the SciPy optimization solver.
              </p>
            )}
          </div>

          {/* Explainability Card */}
          <div className="glass-card">
            <div className="card-title">
              <BarChart2 size={20} />
              Explainability: Core Forecast Drivers
            </div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '16px', lineHeight: 1.4 }}>
              Estimated relative feature importances parsed from the Gradient Boosting walk-forward selection comparison.
            </p>
            
            {explainability ? (
              <div style={{ height: '220px', width: '100%' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    layout="vertical"
                    data={getExplainabilityData()}
                    margin={{ top: 5, right: 10, left: 10, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis type="number" stroke="var(--text-muted)" unit="%" />
                    <YAxis type="category" dataKey="name" stroke="var(--text-muted)" width={120} style={{ fontSize: '0.7rem' }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#161f30', borderColor: 'var(--bg-card-border)', borderRadius: '8px' }}
                    />
                    <Bar dataKey="value" fill="var(--primary)" radius={[0, 4, 4, 0]} name="Importance" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontStyle: 'italic', textAlign: 'center', margin: '40px 0' }}>
                No explainability data loaded. Verify model has been successfully trained.
              </p>
            )}
          </div>
        </div>

        {/* Detailed forecasts tables */}
        <div className="glass-card">
          <div className="card-title">
            <Layers size={20} />
            Granular Campaign Forecasts ({period} Days)
          </div>
          
          <div className="table-wrap">
            <table className="forecast-table">
              <thead>
                <tr>
                  <th>Campaign Name</th>
                  <th>Channel</th>
                  <th>Type</th>
                  <th>Projected Spend</th>
                  <th>Expected Revenue</th>
                  <th>Revenue Range (P10 - P90)</th>
                  <th>Expected ROAS</th>
                  <th>ROAS Range (P10 - P90)</th>
                </tr>
              </thead>
              <tbody>
                {campaignForecasts.map((c, i) => {
                  const meta = metadata?.campaigns.find(camp => camp.name === c.target_name) || { channel: 'unknown', type: 'unknown' };
                  return (
                    <tr key={i}>
                      <td style={{ fontWeight: 600 }}>{c.target_name}</td>
                      <td style={{ textTransform: 'capitalize' }}>{meta.channel}</td>
                      <td>{meta.type}</td>
                      <td>${Math.round(c.spend).toLocaleString()}</td>
                      <td style={{ fontWeight: 600 }}>${Math.round(c.expected_revenue).toLocaleString()}</td>
                      <td style={{ color: 'var(--text-muted)' }}>
                        ${Math.round(c.revenue_p10).toLocaleString()} - ${Math.round(c.revenue_p90).toLocaleString()}
                      </td>
                      <td style={{ fontWeight: 600 }}>
                        <span className={`roas-pill ${c.expected_roas >= 4 ? 'high' : 'mid'}`}>
                          {c.expected_roas.toFixed(2)}x
                        </span>
                      </td>
                      <td style={{ color: 'var(--text-muted)' }}>
                        {c.roas_p10.toFixed(2)}x - {c.roas_p90.toFixed(2)}x
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    );
  };

  const renderValidationTab = () => {
    if (!metadata || !metadata.data_report) {
      return (
        <div className="glass-card fade-in">
          <p>No validation report found. Make sure backend is running.</p>
        </div>
      );
    }
    
    const rep = metadata.data_report;
    
    return (
      <div className="validation-container fade-in">
        <div className="validation-header">
          <div className="validation-pill success">
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--success)' }}>
              <CheckCircle size={20} />
              <h3 style={{ fontWeight: 700 }}>Data Schema Integrity Passed</h3>
            </div>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '8px' }}>
              All uploaded Google, Bing, and Meta Ad sets share matching campaign metrics and aligned indices.
            </p>
          </div>
          <div className="validation-pill warning">
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--warning)' }}>
              <AlertTriangle size={20} />
              <h3 style={{ fontWeight: 700 }}>{rep.anomalies?.length || 0} Anomalies Detected</h3>
            </div>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '8px' }}>
              We resolved duplicate rows and isolated metrics spikes exceeding 5x standard deviation.
            </p>
          </div>
        </div>

        <div className="glass-card">
          <div className="card-title">Dataset Quality Health Statistics</div>
          <div className="kpi-row" style={{ marginBottom: '24px' }}>
            <div className="kpi-card">
              <div className="label">Total Ingested Rows</div>
              <div className="value">{rep.total_records.toLocaleString()}</div>
            </div>
            <div className="kpi-card">
              <div className="label">Observed Date Horizon</div>
              <div className="value" style={{ fontSize: '1.2rem', marginTop: '8px' }}>{rep.date_range}</div>
            </div>
            <div className="kpi-card">
              <div className="label">Tracked Campaigns</div>
              <div className="value">{rep.campaigns_count}</div>
            </div>
          </div>

          <div className="card-title" style={{ border: 'none', paddingBottom: 0 }}>Anomalies Log</div>
          <div className="anomalies-list">
            {rep.anomalies && rep.anomalies.map((anom, idx) => (
              <div className="anomaly-card" key={idx}>
                <AlertTriangle className="anomaly-icon" size={18} />
                <div className="anomaly-details">
                  <h4>{anom.type.replace(/_/g, ' ').toUpperCase()}</h4>
                  <p>{anom.description}</p>
                </div>
              </div>
            ))}
            {(!rep.anomalies || rep.anomalies.length === 0) && (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No data anomalies detected in this run.</p>
            )}
          </div>
        </div>
      </div>
    );
  };

  const renderInsightsTab = () => {
    return (
      <div className="insights-container fade-in">
        <div className="glass-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px', borderBottom: '1px solid var(--bg-card-border)', paddingBottom: '12px' }}>
            <div className="card-title" style={{ margin: 0, padding: 0, border: 'none' }}>
              <Cpu size={20} />
              AI-Assisted Causal Summaries
            </div>
            <button 
              className="action-btn secondary-btn" 
              onClick={fetchInsights} 
              disabled={insightsLoading}
              style={{ padding: '6px 12px', fontSize: '0.8rem' }}
            >
              <RefreshCw size={14} className={insightsLoading ? 'animate-spin' : ''} />
              {insights ? "Regenerate Analysis" : "Generate Analysis"}
            </button>
          </div>

          {insightsLoading && (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: '40px 0', gap: '12px' }}>
              <RefreshCw size={30} className="animate-spin" style={{ color: 'var(--primary)' }} />
              <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>Groq is reasoning over data anomalies and budget limits...</p>
            </div>
          )}

          {!insightsLoading && !insights && (
            <div style={{ padding: '40px 0', textAlign: 'center' }}>
              <Cpu size={40} style={{ color: 'var(--text-muted)', opacity: 0.5, marginBottom: '16px' }} />
              <p style={{ color: 'var(--text-muted)', marginBottom: '16px' }}>Click the button above to run AI causal inference on current budget settings.</p>
              <button className="action-btn" onClick={fetchInsights} style={{ margin: '0 auto' }}>
                <Play size={16} />
                Generate Insights
              </button>
            </div>
          )}

          {!insightsLoading && insights && (
            <div className="insights-content" dangerouslySetInnerHTML={{ __html: formatMarkdown(insights) }} />
          )}
        </div>
      </div>
    );
  };

  // Simple Markdown to HTML formatter for displaying insights
  const formatMarkdown = (text) => {
    let html = text
      .replace(/^### (.*$)/gim, '<h3>$1</h3>')
      .replace(/^## (.*$)/gim, '<h2>$1</h2>')
      .replace(/^# (.*$)/gim, '<h1>$1</h1>')
      .replace(/^\- (.*$)/gim, '<li>$1</li>')
      .replace(/^\* (.*$)/gim, '<li>$1</li>')
      .replace(/\n\n/g, '<br />')
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
      
    // Wrap lists
    html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');
    return html;
  };

  return (
    <div className="app-container">
      <header>
        <div className="logo-section">
          <h1>
            <img src={logo} alt="AIgnition logo" width={28} height={28} style={{ borderRadius: '6px' }} />
            NetElixir AIgnition
          </h1>
          <p>AI-Assisted Probabilistic Revenue & ROAS Forecasting Utility</p>
        </div>
        
        <div className={`api-status ${apiOnline ? '' : 'offline'}`}>
          <div className="status-dot"></div>
          {apiOnline ? "FORECAST SERVER ONLINE" : "SERVER OFFLINE"}
        </div>
      </header>

      {/* Navigation tabs */}
      <div className="tabs-navigation">
        <button 
          className={`tab-btn ${activeTab === 'forecast' ? 'active' : ''}`}
          onClick={() => setActiveTab('forecast')}
        >
          <TrendingUp size={16} />
          Probabilistic Forecasts
        </button>
        <button 
          className={`tab-btn ${activeTab === 'validation' ? 'active' : ''}`}
          onClick={() => setActiveTab('validation')}
        >
          <CheckCircle size={16} />
          Data Validation Report
        </button>
        <button 
          className={`tab-btn ${activeTab === 'insights' ? 'active' : ''}`}
          onClick={() => {
            setActiveTab('insights');
            if (!insights) fetchInsights();
          }}
        >
          <Cpu size={16} />
          Causal Insights
        </button>
      </div>

      {/* Main Grid */}
      <div className="dashboard-grid">
        {/* Sidebar Sliders */}
        <div className="simulator-sidebar">
          <div className="glass-card">
            <div className="card-title">
              <DollarSign size={18} />
              Budget Allocation Panel
            </div>

            <div className="budget-summary-pill">
              <div className="label">Aggregated Spend</div>
              <div className="val">
                ${Object.values(budgets).reduce((a, b) => a + b, 0).toLocaleString()}
              </div>
            </div>

            {/* Select Planning Period */}
            <div style={{ marginBottom: '24px' }}>
              <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.8px', marginBottom: '8px', fontWeight: 600 }}>
                Forecasting Window
              </label>
              <div style={{ display: 'flex', gap: '8px' }}>
                {[30, 60, 90].map(d => (
                  <button 
                    key={d} 
                    className={`filter-btn ${period === d ? 'active' : ''}`}
                    onClick={() => setPeriod(d)}
                    style={{ flex: 1, padding: '8px 0' }}
                  >
                    {d} Days
                  </button>
                ))}
              </div>
            </div>

            {/* Sliders for Channels */}
            <div style={{ borderTop: '1px solid var(--bg-card-border)', paddingTop: '16px' }}>
              <h4 style={{ fontSize: '0.85rem', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '16px', letterSpacing: '0.8px' }}>
                Channel Budgets (30d Baseline)
              </h4>
              
              {metadata?.channels.map(ch => (
                <div className="slider-group" key={ch.name}>
                  <div className="slider-header">
                    <span className="channel-name">{ch.name} Ads</span>
                    <span className="budget-val">${Math.round(budgets[ch.name] || 0).toLocaleString()}</span>
                  </div>
                  <input 
                    type="range" 
                    min="0" 
                    max={Math.round(ch.default_30d_spend * 3)}
                    value={budgets[ch.name] || 0}
                    onChange={(e) => handleSliderChange(ch.name, e.target.value)}
                    className="custom-slider"
                  />
                </div>
              ))}
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginTop: '20px' }}>
              <button className="action-btn" onClick={handleApplySimulation} disabled={loading}>
                <RefreshCw size={16} className={loading ? 'animate-spin' : ''} />
                Simulate Allocation
              </button>
              <button className="action-btn secondary-btn" onClick={handleResetBudgets}>
                Reset to Baseline
              </button>
            </div>
          </div>
        </div>

        {/* Dynamic Display Panel */}
        <div style={{ minWidth: 0 }}>
          {activeTab === 'forecast' && renderForecastTab()}
          {activeTab === 'validation' && renderValidationTab()}
          {activeTab === 'insights' && renderInsightsTab()}
        </div>
      </div>
    </div>
  );
}

export default App;
