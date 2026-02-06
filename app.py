import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Food Demand Forecasting",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
* {
    margin: 0;
    padding: 0;
}

.stApp {
    background: linear-gradient(135deg, #0a0e27 0%, #16213e 50%, #0f3460 100%);
    color: #e8eef7;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}

header, footer {visibility: hidden;}

h1 {
    color: #fff;
    font-weight: 900;
    font-size: 3.5em !important;
    background: linear-gradient(135deg, #00d4ff, #0099ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3em;
    letter-spacing: -1px;
}

h2 {
    color: #e0e7ff;
    font-weight: 800;
    font-size: 1.8em !important;
    margin-top: 1.5em;
    margin-bottom: 0.8em;
    border-left: 4px solid #00d4ff;
    padding-left: 12px;
}

h3 {
    color: #c7d2fe;
    font-weight: 700;
    font-size: 1.2em;
}

.stCaption {
    color: #93c5fd;
    font-size: 1.1em;
    font-weight: 500;
}

/* Input styling */
div[data-baseweb="input"],
div[data-baseweb="select"],
div[data-baseweb="slider"],
.stNumberInput,
.stSelectbox,
.stSlider {
    background-color: rgba(15, 23, 42, 0.8) !important;
    border-radius: 12px !important;
    border: 1px solid rgba(100, 200, 255, 0.3) !important;
}

input, select {
    background-color: rgba(15, 23, 42, 0.9) !important;
    color: #e8eef7 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(100, 200, 255, 0.2) !important;
    padding: 12px 15px !important;
    font-size: 1em !important;
}

input:focus, select:focus {
    border-color: #00d4ff !important;
    box-shadow: 0 0 15px rgba(0, 212, 255, 0.3) !important;
}

/* Button styling */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff 0%, #0099ff 100%);
    color: #0a0e27;
    border-radius: 12px;
    height: 3.2em;
    font-weight: 800;
    border: none;
    font-size: 1.1em;
    box-shadow: 0 8px 25px rgba(0, 212, 255, 0.4);
    transition: all 0.3s ease;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 35px rgba(0, 212, 255, 0.6);
}

.stButton > button:active {
    transform: translateY(0px);
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.15) 0%, rgba(34, 197, 94, 0.1) 100%);
    border: 2px solid rgba(0, 212, 255, 0.3);
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.4);
    text-align: center;
    backdrop-filter: blur(10px);
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: #00d4ff;
    box-shadow: 0 20px 50px rgba(0, 212, 255, 0.3);
    transform: translateY(-5px);
}

.highlight {
    font-size: 48px;
    font-weight: 900;
    background: linear-gradient(135deg, #00d4ff, #22c55e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 15px 0;
}

.metric-label {
    color: #c7d2fe;
    font-size: 1.1em;
    font-weight: 600;
    margin-bottom: 5px;
}

.metric-description {
    color: #93c5fd;
    font-size: 0.95em;
    margin-top: 10px;
}

/* Alert/Status styling */
.stSuccess, .stError, .stWarning {
    border-radius: 12px !important;
    border-left: 5px solid !important;
    padding: 18px 20px !important;
    font-weight: 600;
    margin: 15px 0;
}

.stSuccess {
    border-left-color: #22c55e !important;
    background-color: rgba(34, 197, 94, 0.15) !important;
}

.stError {
    border-left-color: #ef4444 !important;
    background-color: rgba(239, 68, 68, 0.15) !important;
}

.stWarning {
    border-left-color: #f59e0b !important;
    background-color: rgba(245, 158, 11, 0.15) !important;
}

/* Divider */
.stDivider {
    border-color: rgba(0, 212, 255, 0.2) !important;
}

/* Radio buttons */
.stRadio > label {
    color: #e8eef7;
    font-weight: 600;
}

/* Sidebar */
.css-1d391kg {
    background-color: rgba(10, 14, 39, 0.95) !important;
    border-right: 2px solid rgba(0, 212, 255, 0.2);
}

/* Columns spacing */
[data-testid="column"] {
    padding: 15px;
}

/* Animation */
@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.metric-card {
    animation: fadeIn 0.6s ease-out;
}

/* Chart styling */
.stPlotlyContainer {
    background-color: rgba(15, 23, 42, 0.5) !important;
    border-radius: 15px;
    padding: 15px;
    border: 1px solid rgba(0, 212, 255, 0.2);
}

</style>
""", unsafe_allow_html=True)

# Load model with error handling
try:
    model = joblib.load(r"C:\Users\adity\Downloads\Food\food_demand_model.joblib")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Initialize session state
if 'predicted_demand' not in st.session_state:
    st.session_state.predicted_demand = None
if 'planned_qty' not in st.session_state:
    st.session_state.planned_qty = 500

# ============================================================================
# HEADER SECTION
# ============================================================================
st.title("🍽 AI-Based Food Demand Forecasting")
st.caption("Reducing food waste using AI & smart planning")
st.divider()

# ============================================================================
# INPUT SECTION
# ============================================================================
st.markdown("### 📋 Input Parameters")

col1, col2, col3 = st.columns(3, gap="large")

with col1:
    day = st.slider("📅 Day of Month", 1, 31, value=15)

with col2:
    month = st.selectbox("🗓 Month", 
                         list(range(1, 13)), 
                         format_func=lambda x: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][x-1])

with col3:
    weekday = st.selectbox("📆 Weekday", 
                           [(0, "Monday"), (1, "Tuesday"), (2, "Wednesday"), 
                            (3, "Thursday"), (4, "Friday"), (5, "Saturday"), (6, "Sunday")],
                           format_func=lambda x: x[1])
    weekday = weekday[0]

st.markdown("---")

col4, col5, col6 = st.columns(3, gap="large")

with col4:
    weekend = st.radio("📌 Is it Weekend?", 
                       [(0, "No"), (1, "Yes")], 
                       format_func=lambda x: x[1],
                       horizontal=True)
    weekend = weekend[0]

with col5:
    festival = st.radio("🎉 Is it Festival Day?", 
                        [(0, "No"), (1, "Yes")], 
                        format_func=lambda x: x[1],
                        horizontal=True)
    festival = festival[0]

with col6:
    st.session_state.planned_qty = st.number_input(
        "🍛 Planned Cooking Quantity",
        min_value=50,
        max_value=2000,
        value=int(st.session_state.planned_qty),
        step=10
    )

# ============================================================================
# PREDICTION SECTION
# ============================================================================
st.markdown("---")

pred_col1, pred_col2, pred_col3 = st.columns([2, 2, 1], gap="large")

with pred_col1:
    st.write("")

with pred_col2:
    st.write("")

with pred_col3:
    if st.button("🔍 Predict Demand", use_container_width=True):
        input_data = np.array([[day, month, weekday, weekend, festival]])
        st.session_state.predicted_demand = int(model.predict(input_data)[0])

# ============================================================================
# RESULTS SECTION
# ============================================================================
if st.session_state.predicted_demand is not None:
    predicted_demand = st.session_state.predicted_demand
    planned_qty = st.session_state.planned_qty
    
    waste = planned_qty - predicted_demand
    waste_percent = max((waste / planned_qty) * 100, 0)
    
    st.markdown("### 📊 Prediction Results")
    
    metric1, metric2 = st.columns(2, gap="large")
    
    with metric1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Demand</div>
            <div class="highlight">{predicted_demand}</div>
            <div class="metric-description">units required today</div>
        </div>
        """, unsafe_allow_html=True)
    
    with metric2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Food Waste Risk</div>
            <div class="highlight">{waste_percent:.1f}%</div>
            <div class="metric-description">estimated overproduction</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Smart Recommendation
    st.markdown("### 🤖 Smart Recommendation")
    
    if waste_percent > 30:
        st.error("🚨 High waste risk! Reduce cooking quantity or introduce discounts to manage excess inventory.")
    elif waste_percent > 15:
        st.warning("⚠️ Moderate risk. Monitor sales closely and consider adjusting quantities for tomorrow.")
    else:
        st.success("✅ Optimal planning! Your quantity aligns well with predicted demand.")
    
    # Demand Comparison Chart
    st.markdown("### 📈 Demand Comparison")
    
    # Create a better looking chart with matplotlib
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(
        ["Planned Quantity", "Predicted Demand"],
        [planned_qty, predicted_demand],
        color=['#0099ff', '#22c55e'],
        width=0.6,
        edgecolor='white',
        linewidth=2
    )
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=14, fontweight='bold', color='white')
    
    ax.set_ylabel("Units", fontsize=12, fontweight='bold', color='#e8eef7')
    ax.set_title("Planned vs AI Predicted Demand", fontsize=14, fontweight='bold', color='#e8eef7', pad=20)
    ax.set_ylim(0, max(planned_qty, predicted_demand) * 1.15)

    # Style the chart
    ax.set_facecolor((10/255, 14/255, 39/255, 0.5))
    fig.patch.set_facecolor((0, 0, 0, 0))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#444')
    ax.spines['bottom'].set_color('#444')
    ax.tick_params(colors='#e8eef7')
    ax.grid(axis='y', alpha=0.2, linestyle='--', color='#444')

    st.pyplot(fig, use_container_width=True)
    
    # Additional Insights
    st.markdown("### 💡 Additional Insights")
    
    insight1, insight2, insight3 = st.columns(3, gap="large")
    
    with insight1:
        st.metric(
            label="Excess Units",
            value=max(0, waste),
            delta=f"{waste_percent:.1f}% waste"
        )
    
    with insight2:
        shortage = max(0, predicted_demand - planned_qty)
        st.metric(
            label="Shortage Risk",
            value=shortage,
            delta="If demand exceeds plan"
        )
    
    with insight3:
        accuracy_score = min(100, (min(planned_qty, predicted_demand) / max(planned_qty, predicted_demand)) * 100)
        st.metric(
            label="Match Score",
            value=f"{accuracy_score:.1f}%",
            delta="Planning efficiency"
        )
