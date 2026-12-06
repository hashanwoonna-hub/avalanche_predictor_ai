# 🏔️ Avalanche Predictor — AI/ML & Live Global Mountain Telemetry

An interactive **Machine Learning & Generative AI decision-support web application** built with Python and Streamlit to forecast avalanche risk in real time, monitor live mountain telemetry across 25+ global trekking destinations, and analyze historical avalanche disasters.

🔗 **Live Web App:** [Open Avalanche Predictor](https://YOUR_STREAMLIT_APP_URL.streamlit.app)

---

## ✨ Key Features

* **Real-Time ML Risk Predictor:** Powered by a **Random Forest Classifier** (98% test accuracy) evaluating Slope Angle, 24-Hour New Snowfall, Total Snow Depth, Air Temperature, and Wind Speed—complete with **Explainable AI** primary risk drivers, scenario logging, and downloadable **PDF Field Reports**.
* **Live Global Mountain Telemetry:** Connects to the **OpenWeatherMap API** across 25+ famous snow-mountain and trekking regions worldwide (Himalayas, European Alps, Rockies, Andes, Japan, and New Zealand) with an interactive PyDeck map and a **48-Hour Forecast Avalanche Risk % Trend** chart.
* **Historical Avalanche Explorer (12 Major Events):** Interactive map, archival photos, AI root-cause case studies, and a 1-click **"Test These Conditions in Predictor"** simulator.
* **Interactive AI Safety Advisor:** Context-aware **Gemini-powered** backcountry assistant that reads active on-screen weather and terrain parameters to answer trekking safety questions in real time.

---

## 🛠️ Tech Stack

* **Frontend & Visualization:** Streamlit, Plotly, PyDeck, Custom Frosted-Glass CSS
* **Machine Learning:** Scikit-Learn (Random Forest Classifier), Pandas, NumPy
* **APIs & Reporting:** OpenWeatherMap Live & Forecast APIs, Google Gemini API, FPDF2

---

## 🚀 Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd avalanche-predictor-ai
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add your API keys to `api_key.txt` (OpenWeatherMap) and `gemini_key.txt` (Gemini), then launch the app:
   ```bash
   streamlit run app.py
   ```
