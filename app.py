"""
SENTIMENT ANALYSIS PRO - RENDER DEPLOYMENT
"""

import os
import logging
from datetime import datetime
import numpy as np
import joblib
from flask import Flask, request, jsonify, make_response

# -----------------------------------------------------------------------------
# Configuration & Logging
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("SentimentApp")

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# -----------------------------------------------------------------------------
# Global Memory Storage
# -----------------------------------------------------------------------------
analytics_data = {
    "total_predictions": 0, "positive_count": 0, "negative_count": 0,
    "neutral_count": 0, "recent_history": []
}

# -----------------------------------------------------------------------------
# Model Loading
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer (1).pkl")

try:
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    logger.info("ML artifacts loaded successfully.")
except Exception as e:
    logger.error("Failed to load ML artifacts: %s", str(e), exc_info=True)
    vectorizer, model = None, None

# -----------------------------------------------------------------------------
# Core Prediction Logic
# -----------------------------------------------------------------------------
def analyze_sentiment(text: str):
    if not vectorizer or not model:
        raise RuntimeError("Model or Vectorizer is not loaded. Check file paths.")

    transformed_text = vectorizer.transform([text])
    probabilities = model.predict_proba(transformed_text)[0]
    classes = list(model.classes_)

    neg_idx = classes.index('negative') if 'negative' in classes else 0
    pos_idx = classes.index('positive') if 'positive' in classes else 1

    prob_neg = float(probabilities[neg_idx])
    prob_pos = float(probabilities[pos_idx])
    margin = abs(prob_pos - prob_neg)
    
    if margin < 0.18:
        sentiment = "Neutral"
        prob_neutral = 1.0 - margin
        norm_factor = prob_neg + prob_pos + prob_neutral
        prob_neg /= norm_factor; prob_pos /= norm_factor; prob_neutral /= norm_factor
        confidence = float(prob_neutral * 100)
        summary = "The provided text presents a balanced or neutral tone."
    elif prob_pos > prob_neg:
        sentiment = "Positive"
        prob_neutral = (1.0 - margin) * 0.2
        prob_pos = 1.0 - (prob_neg + prob_neutral)
        confidence = float(prob_pos * 100)
        summary = "The provided statement conveys clear positive emotion."
    else:
        sentiment = "Negative"
        prob_neutral = (1.0 - margin) * 0.2
        prob_neg = 1.0 - (prob_pos + prob_neutral)
        confidence = float(prob_neg * 100)
        summary = "The provided statement exhibits negative sentiment."

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "probabilities": {
            "Positive": round(float(prob_pos), 4),
            "Negative": round(float(prob_neg), 4),
            "Neutral": round(float(prob_neutral), 4)
        },
        "character_count": len(text),
        "word_count": len(text.split()),
        "summary": summary,
        "timestamp": datetime.now().strftime("%H:%M:%S")
    }

# -----------------------------------------------------------------------------
# Frontend HTML/CSS/JS (Embedded)
# -----------------------------------------------------------------------------
FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en" data-theme="cyberpunk">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SENTINEL AI - Neural Sentiment Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    :root { --font-main: 'Plus Jakarta Sans', sans-serif; --font-heading: 'Space Grotesk', sans-serif; --transition-smooth: all 0.4s cubic-bezier(0.16, 1, 0.3, 1); }
    [data-theme="cyberpunk"] { --bg-gradient: radial-gradient(circle at 10% 20%, rgba(20, 10, 40, 1) 0%, rgba(10, 5, 20, 1) 90%); --card-bg: rgba(26, 16, 48, 0.65); --card-border: rgba(0, 255, 200, 0.25); --card-hover-border: rgba(255, 0, 128, 0.6); --accent-primary: #00ffc8; --accent-secondary: #ff0080; --text-main: #f3f4f6; --text-muted: #9ca3af; --shadow-color: rgba(0, 255, 200, 0.15); }
    [data-theme="solargold"] { --bg-gradient: radial-gradient(circle at 50% 10%, #1f1607 0%, #0d0a04 100%); --card-bg: rgba(38, 28, 12, 0.65); --card-border: rgba(245, 158, 11, 0.25); --card-hover-border: rgba(251, 191, 36, 0.7); --accent-primary: #f59e0b; --accent-secondary: #fbbf24; --text-main: #fffbeb; --text-muted: #a3907c; --shadow-color: rgba(245, 158, 11, 0.15); }
    [data-theme="purplemagic"] { --bg-gradient: radial-gradient(circle at 50% 20%, #170b28 0%, #0a0413 100%); --card-bg: rgba(36, 17, 61, 0.65); --card-border: rgba(168, 85, 247, 0.3); --card-hover-border: rgba(192, 132, 252, 0.7); --accent-primary: #a855f7; --accent-secondary: #c084fc; --text-main: #faf5ff; --text-muted: #a89bb8; --shadow-color: rgba(168, 85, 247, 0.2); }
    [data-theme="arcticice"] { --bg-gradient: radial-gradient(circle at 20% 20%, #0c1a29 0%, #050b12 100%); --card-bg: rgba(18, 38, 58, 0.65); --card-border: rgba(56, 189, 248, 0.25); --card-hover-border: rgba(125, 211, 252, 0.7); --accent-primary: #38bdf8; --accent-secondary: #7dd3fc; --text-main: #f0f9ff; --text-muted: #8aa4b8; --shadow-color: rgba(56, 189, 248, 0.18); }
    [data-theme="emeraldforest"] { --bg-gradient: radial-gradient(circle at 50% 30%, #072318 0%, #03100a 100%); --card-bg: rgba(14, 43, 31, 0.65); --card-border: rgba(16, 185, 129, 0.25); --card-hover-border: rgba(52, 211, 153, 0.7); --accent-primary: #10b981; --accent-secondary: #34d399; --text-main: #ecfdf5; --text-muted: #84a999; --shadow-color: rgba(16, 185, 129, 0.18); }
    [data-theme="midnightblue"] { --bg-gradient: radial-gradient(circle at 80% 20%, #0a1329 0%, #030612 100%); --card-bg: rgba(18, 29, 58, 0.65); --card-border: rgba(99, 102, 241, 0.25); --card-hover-border: rgba(129, 140, 248, 0.7); --accent-primary: #6366f1; --accent-secondary: #818cf8; --text-main: #eef2ff; --text-muted: #8c97b8; --shadow-color: rgba(99, 102, 241, 0.18); }
    [data-theme="crimsonred"] { --bg-gradient: radial-gradient(circle at 50% 10%, #280a0f 0%, #100305 100%); --card-bg: rgba(54, 15, 23, 0.65); --card-border: rgba(244, 63, 94, 0.25); --card-hover-border: rgba(251, 113, 133, 0.7); --accent-primary: #f43f5e; --accent-secondary: #fb7185; --text-main: #fff1f2; --text-muted: #ba8c93; --shadow-color: rgba(244, 63, 94, 0.2); }
    [data-theme="oceanwave"] { --bg-gradient: radial-gradient(circle at 30% 30%, #08232c 0%, #020e13 100%); --card-bg: rgba(12, 48, 59, 0.65); --card-border: rgba(6, 182, 212, 0.25); --card-hover-border: rgba(34, 211, 238, 0.7); --accent-primary: #06b6d4; --accent-secondary: #22d3ee; --text-main: #ecfeff; --text-muted: #83a5ad; --shadow-color: rgba(6, 182, 212, 0.18); }
    [data-theme="aurora"] { --bg-gradient: linear-gradient(135deg, #091c1b 0%, #141029 50%, #071720 100%); --card-bg: rgba(20, 36, 44, 0.65); --card-border: rgba(45, 212, 191, 0.25); --card-hover-border: rgba(167, 139, 250, 0.7); --accent-primary: #2dd4bf; --accent-secondary: #a78bfa; --text-main: #f0fdfa; --text-muted: #8ca3a2; --shadow-color: rgba(45, 212, 191, 0.2); }
    [data-theme="obsidiandark"] { --bg-gradient: radial-gradient(circle at 50% 50%, #141417 0%, #08080a 100%); --card-bg: rgba(28, 28, 33, 0.75); --card-border: rgba(255, 255, 255, 0.12); --card-hover-border: rgba(255, 255, 255, 0.35); --accent-primary: #e4e4e7; --accent-secondary: #a1a1aa; --text-main: #fafafa; --text-muted: #71717a; --shadow-color: rgba(0, 0, 0, 0.4); }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: var(--font-main); background: var(--bg-gradient); background-attachment: fixed; color: var(--text-main); min-height: 100vh; display: flex; flex-direction: column; overflow-x: hidden; transition: var(--transition-smooth); }
    body::before { content: ""; position: fixed; top: 0; left: 0; right: 0; bottom: 0; background-image: linear-gradient(rgba(255, 255, 255, 0.02) 1px, transparent 1px), linear-gradient(90deg, rgba(255, 255, 255, 0.02) 1px, transparent 1px); background-size: 40px 40px; pointer-events: none; z-index: 0; }
    .app-container { position: relative; z-index: 1; max-width: 1440px; margin: 0 auto; padding: 0 1.5rem 3rem 1.5rem; width: 100%; }
    .header-nav { display: flex; align-items: center; justify-content: space-between; padding: 1.25rem 2rem; margin-top: 1rem; margin-bottom: 2rem; background: var(--card-bg); backdrop-filter: blur(16px); border: 1px solid var(--card-border); border-radius: 1.25rem; box-shadow: 0 20px 40px var(--shadow-color); transition: var(--transition-smooth); }
    .brand-logo { display: flex; align-items: center; gap: 0.85rem; font-family: var(--font-heading); font-size: 1.45rem; font-weight: 700; color: var(--text-main); text-decoration: none; }
    .logo-icon { width: 42px; height: 42px; border-radius: 12px; background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary)); display: flex; align-items: center; justify-content: center; color: #000; font-size: 1.2rem; box-shadow: 0 0 20px var(--accent-primary); }
    .theme-dropdown { background: rgba(0, 0, 0, 0.4); border: 1px solid var(--card-border); color: var(--text-main); padding: 0.6rem 1.2rem; border-radius: 0.75rem; font-family: var(--font-main); font-weight: 600; cursor: pointer; outline: none; transition: var(--transition-smooth); }
    .hero-stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1.25rem; margin-bottom: 2rem; }
    .stat-card { background: var(--card-bg); backdrop-filter: blur(14px); border: 1px solid var(--card-border); border-radius: 1.25rem; padding: 1.5rem; display: flex; align-items: center; gap: 1.25rem; transition: var(--transition-smooth); }
    .stat-card:hover { transform: translateY(-4px); border-color: var(--card-hover-border); box-shadow: 0 15px 35px var(--shadow-color); }
    .stat-icon { width: 52px; height: 52px; border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 1.4rem; background: rgba(255, 255, 255, 0.05); border: 1px solid var(--card-border); }
    .stat-meta h4 { font-size: 0.8rem; text-transform: uppercase; color: var(--text-muted); margin-bottom: 0.25rem; }
    .stat-meta .counter-val { font-family: var(--font-heading); font-size: 1.75rem; font-weight: 700; color: var(--text-main); }
    .dashboard-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 1.75rem; margin-bottom: 2rem; }
    @media (max-width: 1024px) { .dashboard-grid { grid-template-columns: 1fr; } }
    .glass-card { background: var(--card-bg); backdrop-filter: blur(16px); border: 1px solid var(--card-border); border-radius: 1.5rem; padding: 2rem; transition: var(--transition-smooth); }
    .card-title-bar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.5rem; }
    .card-title-bar h2 { font-family: var(--font-heading); font-size: 1.25rem; font-weight: 600; display: flex; align-items: center; gap: 0.6rem; }
    .input-textarea { width: 100%; height: 180px; background: rgba(0, 0, 0, 0.35); border: 1px solid var(--card-border); border-radius: 1rem; padding: 1.2rem; color: var(--text-main); font-family: var(--font-main); font-size: 1rem; line-height: 1.6; resize: vertical; outline: none; transition: var(--transition-smooth); }
    .input-textarea:focus { border-color: var(--accent-primary); box-shadow: 0 0 20px var(--shadow-color); }
    .input-footer { display: flex; align-items: center; justify-content: space-between; margin-top: 1rem; }
    .btn-action-group { display: flex; gap: 0.75rem; }
    .btn-glow { background: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary)); color: #000; font-weight: 700; font-family: var(--font-heading); font-size: 0.95rem; border: none; padding: 0.8rem 1.8rem; border-radius: 0.85rem; cursor: pointer; display: inline-flex; align-items: center; gap: 0.5rem; transition: var(--transition-smooth); box-shadow: 0 5px 20px var(--shadow-color); }
    .btn-glow:hover { transform: translateY(-2px); filter: brightness(1.1); }
    .btn-secondary-action { background: rgba(255, 255, 255, 0.06); color: var(--text-main); border: 1px solid var(--card-border); padding: 0.8rem 1.2rem; border-radius: 0.85rem; font-weight: 600; cursor: pointer; transition: var(--transition-smooth); }
    .btn-secondary-action:hover { background: rgba(255, 255, 255, 0.12); border-color: var(--accent-primary); }
    .result-display { display: none; margin-top: 1.75rem; padding-top: 1.75rem; border-top: 1px dashed var(--card-border); animation: fadeIn 0.5s ease forwards; }
    .result-badge-container { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.25rem; }
    .sentiment-badge { display: inline-flex; align-items: center; gap: 0.6rem; padding: 0.6rem 1.4rem; border-radius: 2rem; font-family: var(--font-heading); font-size: 1.15rem; font-weight: 700; text-transform: uppercase; }
    .badge-positive { background: rgba(16, 185, 129, 0.2); color: #10b981; border: 1px solid #10b981; }
    .badge-negative { background: rgba(244, 63, 94, 0.2); color: #f43f5e; border: 1px solid #f43f5e; }
    .badge-neutral { background: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid #f59e0b; }
    .progress-bar-wrapper { margin-bottom: 1.2rem; }
    .progress-labels { display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.4rem; }
    .progress-track { width: 100%; height: 10px; background: rgba(0, 0, 0, 0.4); border-radius: 10px; overflow: hidden; display: flex; }
    .progress-fill { height: 100%; width: 0%; transition: width 1s cubic-bezier(0.16, 1, 0.3, 1); }
    .summary-text-box { background: rgba(0, 0, 0, 0.25); border-left: 3px solid var(--accent-primary); padding: 0.9rem 1.2rem; border-radius: 0.5rem; font-size: 0.92rem; color: var(--text-muted); }
    .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 2rem; }
    @media (max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }
    .chart-box { position: relative; height: 280px; width: 100%; }
    .history-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
    .history-table th { text-align: left; padding: 0.9rem; background: rgba(0,0,0,0.3); color: var(--text-muted); border-bottom: 1px solid var(--card-border); }
    .history-table td { padding: 0.9rem; border-bottom: 1px solid rgba(255, 255, 255, 0.05); }
    .toast-container { position: fixed; bottom: 2rem; right: 2rem; z-index: 999; display: flex; flex-direction: column; gap: 0.75rem; }
    .toast { background: var(--card-bg); backdrop-filter: blur(20px); border: 1px solid var(--accent-primary); padding: 1rem 1.5rem; border-radius: 1rem; display: flex; align-items: center; gap: 0.75rem; font-weight: 600; animation: slideInRight 0.3s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes slideInRight { from { transform: translateX(100%); opacity: 0; } to { transform: translateX(0); opacity: 1; } }
  </style>
</head>
<body>

  <div class="app-container">
    <header class="header-nav">
      <a href="#" class="brand-logo">
        <div class="logo-icon"><i class="fa-solid fa-brain"></i></div>
        <div>SENTINEL <span style="color: var(--accent-primary)">AI</span>
          <div style="font-size: 0.65rem; color: var(--text-muted); font-weight: 500;">MultinomialNB • 3-Class Engine</div>
        </div>
      </a>
      <div class="theme-selector-container">
        <select id="themeSelect" class="theme-dropdown" onchange="switchTheme(this.value)">
          <option value="cyberpunk">1. Cyberpunk</option>
          <option value="solargold">2. Solar Gold</option>
          <option value="purplemagic">3. Purple Magic</option>
          <option value="arcticice">4. Arctic Ice</option>
          <option value="emeraldforest">5. Emerald Forest</option>
          <option value="midnightblue">6. Midnight Blue</option>
          <option value="crimsonred">7. Crimson Red</option>
          <option value="oceanwave">8. Ocean Wave</option>
          <option value="aurora">9. Aurora</option>
          <option value="obsidiandark">10. Obsidian Dark</option>
        </select>
      </div>
    </header>

    <section class="hero-stats-grid">
      <div class="stat-card">
        <div class="stat-icon" style="color: var(--accent-primary);"><i class="fa-solid fa-bolt"></i></div>
        <div class="stat-meta"><h4>Total Analyzed</h4><div class="counter-val" id="statTotal">0</div></div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="color: #10b981;"><i class="fa-solid fa-face-smile"></i></div>
        <div class="stat-meta"><h4>Positive</h4><div class="counter-val" id="statPos">0</div></div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="color: #f59e0b;"><i class="fa-solid fa-face-meh"></i></div>
        <div class="stat-meta"><h4>Neutral</h4><div class="counter-val" id="statNeu">0</div></div>
      </div>
      <div class="stat-card">
        <div class="stat-icon" style="color: #f43f5e;"><i class="fa-solid fa-face-frown"></i></div>
        <div class="stat-meta"><h4>Negative</h4><div class="counter-val" id="statNeg">0</div></div>
      </div>
    </section>

    <div class="dashboard-grid">
      <section class="glass-card">
        <div class="card-title-bar">
          <h2><i class="fa-solid fa-terminal" style="color: var(--accent-primary)"></i> Inference Workspace</h2>
          <span style="font-size: 0.8rem; color: var(--text-muted)">TF-IDF Vector Space</span>
        </div>
        <textarea id="inputText" class="input-textarea" placeholder="Type or paste any text..." oninput="updateCharCount()"></textarea>
        <div class="input-footer">
          <div class="char-badge" id="charCount" style="color: var(--text-muted)">0 characters | 0 words</div>
          <div class="btn-action-group">
            <button class="btn-secondary-action" onclick="loadSampleText()"><i class="fa-solid fa-lightbulb"></i> Sample</button>
            <button class="btn-secondary-action" onclick="clearInput()"><i class="fa-solid fa-trash-can"></i></button>
            <button class="btn-glow" id="analyzeBtn" onclick="runAnalysis()"><i class="fa-solid fa-wand-magic-sparkles"></i> Predict</button>
          </div>
        </div>

        <div class="result-display" id="resultContainer">
          <div class="result-badge-container">
            <div>
              <div style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase;">Classified Target</div>
              <div id="sentimentBadge" class="sentiment-badge"></div>
            </div>
            <div style="text-align: right;">
              <div style="font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase;">Confidence</div>
              <div id="confidenceScore" style="font-family: var(--font-heading); font-size: 1.5rem; font-weight: 700;"></div>
            </div>
          </div>
          <div class="progress-bar-wrapper">
            <div class="progress-labels">
              <span>Positive (<span id="posPct">0%</span>)</span>
              <span>Neutral (<span id="neuPct">0%</span>)</span>
              <span>Negative (<span id="negPct">0%</span>)</span>
            </div>
            <div class="progress-track">
              <div id="posFill" class="progress-fill" style="background: #10b981;"></div>
              <div id="neuFill" class="progress-fill" style="background: #f59e0b;"></div>
              <div id="negFill" class="progress-fill" style="background: #f43f5e;"></div>
            </div>
          </div>
          <div class="summary-text-box" id="resultExplanation"></div>
        </div>
      </section>

      <section class="glass-card">
        <div class="card-title-bar">
          <h2><i class="fa-solid fa-chart-pie" style="color: var(--accent-secondary)"></i> Polarity Radar</h2>
        </div>
        <div class="chart-box"><canvas id="polarityRadarChart"></canvas></div>
      </section>
    </div>

    <div class="charts-grid">
      <div class="glass-card">
        <div class="card-title-bar"><h2><i class="fa-solid fa-chart-simple" style="color: var(--accent-primary)"></i> Aggregate Share</h2></div>
        <div class="chart-box"><canvas id="distributionDonutChart"></canvas></div>
      </div>
      <div class="glass-card">
        <div class="card-title-bar"><h2><i class="fa-solid fa-chart-line" style="color: var(--accent-secondary)"></i> Trend</h2></div>
        <div class="chart-box"><canvas id="trendLineChart"></canvas></div>
      </div>
    </div>

    <section class="glass-card">
      <div class="card-title-bar">
        <h2><i class="fa-solid fa-clock-rotate-left" style="color: var(--accent-primary)"></i> Log</h2>
        <button class="btn-secondary-action" onclick="clearHistory()"><i class="fa-solid fa-broom"></i> Reset</button>
      </div>
      <div style="overflow-x: auto;">
        <table class="history-table">
          <thead><tr><th>ID</th><th>Input</th><th>Classification</th><th>Confidence</th><th>Time</th></tr></thead>
          <tbody id="historyTableBody">
            <tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 2rem;">No inferences yet.</td></tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <div class="toast-container" id="toastContainer"></div>

  <script>
    let radarChart, donutChart, trendChart;

    document.addEventListener("DOMContentLoaded", () => { initCharts(); fetchAnalytics(); });

    function switchTheme(t) {
      document.documentElement.setAttribute("data-theme", t);
      showToast("Theme updated: " + t.toUpperCase());
      updateChartColors();
    }

    function updateCharCount() {
      const val = document.getElementById("inputText").value;
      const w = val.trim() ? val.trim().split(/\s+/).length : 0;
      document.getElementById("charCount").innerText = `${val.length} chars | ${w} words`;
    }

    function clearInput() {
      document.getElementById("inputText").value = "";
      updateCharCount();
      document.getElementById("resultContainer").style.display = "none";
    }

    function loadSampleText() {
      const s = ["This film was an absolute masterpiece!", "A thoroughly boring and poor waste of time.", "The cinematography was decent, plot felt average."];
      document.getElementById("inputText").value = s[Math.floor(Math.random() * s.length)];
      updateCharCount();
    }

    function showToast(m) {
      const c = document.getElementById("toastContainer");
      const t = document.createElement("div");
      t.className = "toast"; t.innerHTML = `<i class="fa-solid fa-circle-check" style="color: var(--accent-primary)"></i> ${m}`;
      c.appendChild(t); setTimeout(() => t.remove(), 3500);
    }

    async function runAnalysis() {
      const text = document.getElementById("inputText").value.trim();
      if (!text) return showToast("Provide text first.");
      const btn = document.getElementById("analyzeBtn");
      btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing...`; btn.disabled = true;

      try {
        const res = await fetch("/api/predict", { method: "POST", body: JSON.stringify({text}) });
        const data = await res.json();
        if (data.status === "success") {
          renderResult(data.data);
          updateCounters(data.analytics);
          fetchAnalytics();
          showToast(`Classified: ${data.data.sentiment}`);
        } else { showToast("Error: " + data.message); }
      } catch (err) { showToast("API error."); } finally {
        btn.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> Predict`; btn.disabled = false;
      }
    }

    function renderResult(r) {
      document.getElementById("resultContainer").style.display = "block";
      const b = document.getElementById("sentimentBadge");
      b.className = "sentiment-badge";
      if (r.sentiment === "Positive") { b.classList.add("badge-positive"); b.innerHTML = `<i class="fa-solid fa-arrow-up"></i> Positive`; }
      else if (r.sentiment === "Negative") { b.classList.add("badge-negative"); b.innerHTML = `<i class="fa-solid fa-arrow-down"></i> Negative`; }
      else { b.classList.add("badge-neutral"); b.innerHTML = `<i class="fa-solid fa-minus"></i> Neutral`; }
      
      document.getElementById("confidenceScore").innerText = r.confidence + "%";
      document.getElementById("resultExplanation").innerText = r.summary;

      const p = (r.probabilities.Positive * 100).toFixed(1);
      const n = (r.probabilities.Neutral * 100).toFixed(1);
      const ng = (r.probabilities.Negative * 100).toFixed(1);
      
      document.getElementById("posPct").innerText = p+"%"; document.getElementById("neuPct").innerText = n+"%"; document.getElementById("negPct").innerText = ng+"%";
      document.getElementById("posFill").style.width = p+"%"; document.getElementById("neuFill").style.width = n+"%"; document.getElementById("negFill").style.width = ng+"%";
      radarChart.data.datasets[0].data = [p, n, ng]; radarChart.update();
    }

    function updateCounters(s) {
      document.getElementById("statTotal").innerText = s.total; document.getElementById("statPos").innerText = s.positive;
      document.getElementById("statNeu").innerText = s.neutral; document.getElementById("statNeg").innerText = s.negative;
    }

    async function fetchAnalytics() {
      try {
        const res = await (await fetch("/api/analytics")).json();
        if (res.status === "success") {
          updateCounters(res.analytics);
          donutChart.data.datasets[0].data = [res.analytics.positive, res.analytics.neutral, res.analytics.negative]; donutChart.update();
          const tb = document.getElementById("historyTableBody");
          if (!res.analytics.history.length) tb.innerHTML = `<tr><td colspan="5" style="text-align:center;padding:2rem;">No data</td></tr>`;
          else {
            tb.innerHTML = res.analytics.history.map(i => `<tr><td>#${i.id}</td><td><strong>${i.text.replace(/</g, "&lt;")}</strong></td><td style="color:${i.sentiment=='Positive'?'#10b981':i.sentiment=='Negative'?'#f43f5e':'#f59e0b'}">${i.sentiment}</td><td>${i.confidence}%</td><td>${i.timestamp}</td></tr>`).join("");
            trendChart.data.labels = res.analytics.history.slice(0,10).reverse().map(i => i.timestamp);
            trendChart.data.datasets[0].data = res.analytics.history.slice(0,10).reverse().map(i => i.confidence);
            trendChart.update();
          }
        }
      } catch (e) {}
    }
    async function clearHistory() { await fetch("/api/clear-history", { method: "POST" }); fetchAnalytics(); showToast("Reset done."); }

    function initCharts() {
      const o = { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } };
      radarChart = new Chart(document.getElementById('polarityRadarChart'), { type: 'radar', data: { labels: ['Pos','Neu','Neg'], datasets: [{ data: [33,33,33], backgroundColor: 'rgba(0, 255, 200, 0.2)', borderColor: '#00ffc8', borderWidth: 2 }] }, options: {...o, scales: { r: { ticks:{display:false, max:100}, pointLabels: {color:'#fff'} } } } });
      donutChart = new Chart(document.getElementById('distributionDonutChart'), { type: 'doughnut', data: { labels: ['Pos','Neu','Neg'], datasets: [{ data: [0,0,0], backgroundColor: ['#10b981','#f59e0b','#f43f5e'], borderColor:'transparent' }] }, options: { ...o, plugins: { legend: { display: true, position: 'bottom', labels: {color:'#fff'} } }, cutout: '65%' } });
      trendChart = new Chart(document.getElementById('trendLineChart'), { type: 'line', data: { labels: [], datasets: [{ data: [], borderColor: '#00ffc8', fill: true, backgroundColor: 'rgba(0,255,200,0.1)' }] }, options: {...o, scales: {y: {max:100, min:0}}} });
    }
    function updateChartColors() {
      const c = getComputedStyle(document.documentElement).getPropertyValue('--accent-primary').trim();
      radarChart.data.datasets[0].borderColor = c; radarChart.data.datasets[0].backgroundColor = c+'33'; radarChart.update();
      trendChart.data.datasets[0].borderColor = c; trendChart.data.datasets[0].backgroundColor = c+'15'; trendChart.update();
    }
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    return make_response(FRONTEND_HTML)

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"status": "error", "message": "Input text cannot be empty."}), 400

        result = analyze_sentiment(text)

        analytics_data["total_predictions"] += 1
        if result["sentiment"] == "Positive": analytics_data["positive_count"] += 1
        elif result["sentiment"] == "Negative": analytics_data["negative_count"] += 1
        else: analytics_data["neutral_count"] += 1

        analytics_data["recent_history"].insert(0, {
            "id": analytics_data["total_predictions"],
            "text": text if len(text) <= 75 else text[:72] + "...",
            "sentiment": result["sentiment"],
            "confidence": result["confidence"],
            "timestamp": result["timestamp"]
        })
        if len(analytics_data["recent_history"]) > 15: analytics_data["recent_history"].pop()

        return jsonify({
            "status": "success", "data": result,
            "analytics": {
                "total": analytics_data["total_predictions"], "positive": analytics_data["positive_count"],
                "negative": analytics_data["negative_count"], "neutral": analytics_data["neutral_count"]
            }
        }), 200
    except Exception as e:
        logger.error("Inference Error: %s", str(e), exc_info=True)
        return jsonify({"status": "error", "message": f"Inference pipeline failure: {str(e)}"}), 500

@app.route("/api/analytics", methods=["GET"])
def get_analytics():
    return jsonify({
        "status": "success",
        "analytics": {
            "total": analytics_data["total_predictions"], "positive": analytics_data["positive_count"],
            "negative": analytics_data["negative_count"], "neutral": analytics_data["neutral_count"],
            "history": analytics_data["recent_history"]
        }
    })

@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    analytics_data["total_predictions"] = 0
    analytics_data["positive_count"] = 0
    analytics_data["negative_count"] = 0
    analytics_data["neutral_count"] = 0
    analytics_data["recent_history"].clear()
    return jsonify({"status": "success", "message": "History and metrics reset."})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy" if vectorizer and model else "degraded",
        "vectorizer_loaded": vectorizer is not None, "model_loaded": model is not None
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
