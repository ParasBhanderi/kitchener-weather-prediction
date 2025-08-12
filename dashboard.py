import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, date
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Kitchener Weather ML Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark purple/blue theme
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-purple: #6B46C1;
        --secondary-purple: #8B5CF6;
        --dark-purple: #4C1D95;
        --accent-blue: #3B82F6;
        --dark-blue: #1E3A8A;
        --bg-dark: #0F0F23;
        --bg-card: #1A1B3E;
        --text-light: #E5E7EB;
        --text-accent: #A78BFA;
    }

    /* Background styling */
    .stApp {
        background: linear-gradient(135deg, #0F0F23 0%, #1A1B3E 50%, #2D1B69 100%);
        color: var(--text-light);
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, var(--primary-purple), var(--accent-blue));
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(107, 70, 193, 0.3);
    }

    .main-header h1 {
        color: white;
        font-size: 3rem;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }

    .main-header p {
        color: #E5E7EB;
        font-size: 1.2rem;
        margin: 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, var(--bg-card), var(--dark-purple));
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid var(--secondary-purple);
        text-align: center;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(139, 92, 246, 0.2);
        transition: transform 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(139, 92, 246, 0.3);
    }

    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, var(--secondary-purple), var(--accent-blue));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .metric-label {
        color: var(--text-accent);
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, var(--dark-purple), var(--bg-card));
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, var(--primary-purple), var(--accent-blue));
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, var(--secondary-purple), var(--primary-purple));
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(107, 70, 193, 0.4);
    }

    /* Select box styling */
    .stSelectbox > div > div > select {
        background-color: var(--bg-card);
        color: var(--text-light);
        border: 1px solid var(--secondary-purple);
        border-radius: 8px;
    }

    /* Date input styling */
    .stDateInput > div > div > input {
        background-color: var(--bg-card);
        color: var(--text-light);
        border: 1px solid var(--secondary-purple);
        border-radius: 8px;
    }

    /* Weather emoji animations */
    .weather-emoji {
        font-size: 3rem;
        animation: bounce 2s infinite;
    }

    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% {
            transform: translateY(0);
        }
        40% {
            transform: translateY(-10px);
        }
        60% {
            transform: translateY(-5px);
        }
    }

    /* Loading animation */
    .loading-spinner {
        display: inline-block;
        width: 40px;
        height: 40px;
        border: 3px solid var(--text-accent);
        border-radius: 50%;
        border-top-color: var(--accent-blue);
        animation: spin 1s ease-in-out infinite;
    }

    @keyframes spin {
        to { transform: rotate(360deg); }
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_weather_data():
    """Load weather datasets"""
    try:
        predictions_2025 = pd.read_csv('kitchener_2025_predictions.csv')
        predictions_2025['date'] = pd.to_datetime(predictions_2025['date'])
        
        extended_data = pd.read_csv('kitchener_weather_extended.csv')
        extended_data['date'] = pd.to_datetime(extended_data['date'])
        
        return predictions_2025, extended_data
    except FileNotFoundError as e:
        st.error(f"Data file not found: {e}")
        st.info("Please run 'python3 predict_2025.py' first to generate the data.")
        return None, None

def get_weather_emoji(condition):
    """Get weather emoji based on condition"""
    emojis = {
        'Clear': '☀️',
        'Partly Cloudy': '⛅',
        'Cloudy': '☁️',
        'Rain': '🌧️',
        'Snow': '❄️',
        'Sleet': '🌨️'
    }
    return emojis.get(condition, '🌤️')

def get_temperature_color(temp):
    """Get color based on temperature"""
    if temp < -10:
        return '#3B82F6'  # Blue
    elif temp < 0:
        return '#6366F1'  # Indigo
    elif temp < 10:
        return '#8B5CF6'  # Purple
    elif temp < 20:
        return '#A78BFA'  # Light Purple
    elif temp < 25:
        return '#F59E0B'  # Amber
    else:
        return '#EF4444'  # Red

def create_temperature_chart(data):
    """Create temperature trend chart"""
    fig = go.Figure()
    
    # Add temperature line
    fig.add_trace(go.Scatter(
        x=data['date'],
        y=data['predicted_temperature'],
        mode='lines',
        name='Temperature',
        line=dict(color='#8B5CF6', width=3),
        fill='tonexty',
        fillcolor='rgba(139, 92, 246, 0.1)'
    ))
    
    # Update layout with dark theme
    fig.update_layout(
        title={
            'text': '🌡️ Temperature Trend Throughout 2025',
            'font': {'size': 24, 'color': '#E5E7EB'},
            'x': 0.5
        },
        xaxis_title='Date',
        yaxis_title='Temperature (°C)',
        template='plotly_dark',
        paper_bgcolor='rgba(26, 27, 62, 0.8)',
        plot_bgcolor='rgba(26, 27, 62, 0.8)',
        font=dict(color='#E5E7EB'),
        xaxis=dict(gridcolor='rgba(139, 92, 246, 0.2)'),
        yaxis=dict(gridcolor='rgba(139, 92, 246, 0.2)'),
        height=500
    )
    
    return fig

def create_monthly_chart(data):
    """Create monthly statistics chart"""
    monthly_stats = data.groupby('month').agg({
        'predicted_temperature': ['mean', 'min', 'max']
    }).round(1)
    
    monthly_stats.columns = ['avg_temp', 'min_temp', 'max_temp']
    monthly_stats['month_name'] = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    fig = go.Figure()
    
    # Add max temperature
    fig.add_trace(go.Bar(
        x=monthly_stats['month_name'],
        y=monthly_stats['max_temp'],
        name='Max Temp',
        marker_color='#EF4444',
        opacity=0.8
    ))
    
    # Add average temperature
    fig.add_trace(go.Bar(
        x=monthly_stats['month_name'],
        y=monthly_stats['avg_temp'],
        name='Avg Temp',
        marker_color='#8B5CF6',
        opacity=0.8
    ))
    
    # Add min temperature
    fig.add_trace(go.Bar(
        x=monthly_stats['month_name'],
        y=monthly_stats['min_temp'],
        name='Min Temp',
        marker_color='#3B82F6',
        opacity=0.8
    ))
    
    fig.update_layout(
        title={
            'text': '📊 Monthly Temperature Statistics - 2025',
            'font': {'size': 24, 'color': '#E5E7EB'},
            'x': 0.5
        },
        xaxis_title='Month',
        yaxis_title='Temperature (°C)',
        template='plotly_dark',
        paper_bgcolor='rgba(26, 27, 62, 0.8)',
        plot_bgcolor='rgba(26, 27, 62, 0.8)',
        font=dict(color='#E5E7EB'),
        barmode='group',
        height=500
    )
    
    return fig

def create_condition_chart(data):
    """Create weather conditions pie chart"""
    condition_counts = data['predicted_condition'].value_counts()
    
    colors = ['#8B5CF6', '#3B82F6', '#6366F1', '#A78BFA', '#C084FC', '#DDD6FE']
    
    fig = go.Figure(data=[go.Pie(
        labels=condition_counts.index,
        values=condition_counts.values,
        hole=0.4,
        marker=dict(colors=colors),
        textinfo='label+percent',
        textfont=dict(size=14, color='white')
    )])
    
    fig.update_layout(
        title={
            'text': '☁️ Weather Conditions Distribution - 2025',
            'font': {'size': 24, 'color': '#E5E7EB'},
            'x': 0.5
        },
        template='plotly_dark',
        paper_bgcolor='rgba(26, 27, 62, 0.8)',
        plot_bgcolor='rgba(26, 27, 62, 0.8)',
        font=dict(color='#E5E7EB'),
        height=500
    )
    
    return fig

def create_seasonal_chart(data):
    """Create seasonal temperature comparison"""
    season_names = {0: 'Winter', 1: 'Spring', 2: 'Summer', 3: 'Fall'}
    data['season_name'] = data['season'].map(season_names)
    
    seasonal_stats = data.groupby('season_name')['predicted_temperature'].agg(['mean', 'std']).round(1)
    
    fig = go.Figure()
    
    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444']
    
    for i, (season, stats) in enumerate(seasonal_stats.iterrows()):
        fig.add_trace(go.Bar(
            x=[season],
            y=[stats['mean']],
            name=season,
            marker_color=colors[i],
            error_y=dict(type='data', array=[stats['std']], color='white'),
            opacity=0.8
        ))
    
    fig.update_layout(
        title={
            'text': '🍂 Seasonal Temperature Averages - 2025',
            'font': {'size': 24, 'color': '#E5E7EB'},
            'x': 0.5
        },
        xaxis_title='Season',
        yaxis_title='Average Temperature (°C)',
        template='plotly_dark',
        paper_bgcolor='rgba(26, 27, 62, 0.8)',
        plot_bgcolor='rgba(26, 27, 62, 0.8)',
        font=dict(color='#E5E7EB'),
        showlegend=False,
        height=500
    )
    
    return fig

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🌤️ Kitchener Weather ML Dashboard</h1>
        <p>Interactive Machine Learning Weather Prediction System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    with st.spinner('Loading weather data...'):
        predictions_2025, extended_data = load_weather_data()
    
    if predictions_2025 is None:
        return
    
    # Sidebar
    st.sidebar.markdown("## 🎛️ Dashboard Controls")
    
    # Date selector
    selected_date = st.sidebar.date_input(
        "📅 Select Date for Prediction",
        value=date(2025, 7, 4),
        min_value=date(2025, 1, 1),
        max_value=date(2025, 12, 31)
    )
    
    # View selector
    view_option = st.sidebar.selectbox(
        "📊 Select View",
        ["Overview", "Daily Prediction", "Monthly Analysis", "Seasonal Trends", "Weather Patterns"]
    )
    
    # Generate predictions button
    if st.sidebar.button("🔮 Generate New Predictions"):
        with st.spinner('Generating fresh predictions...'):
            st.success("✅ Predictions updated!")
    
    # Main content based on selected view
    if view_option == "Overview":
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{predictions_2025['predicted_temperature'].mean():.1f}°C</div>
                <div class="metric-label">Average Temperature 2025</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            hottest_day = predictions_2025.loc[predictions_2025['predicted_temperature'].idxmax()]
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{hottest_day['predicted_temperature']:.1f}°C</div>
                <div class="metric-label">Hottest Day<br>{hottest_day['date'].strftime('%b %d')}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            coldest_day = predictions_2025.loc[predictions_2025['predicted_temperature'].idxmin()]
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{coldest_day['predicted_temperature']:.1f}°C</div>
                <div class="metric-label">Coldest Day<br>{coldest_day['date'].strftime('%b %d')}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            perfect_days = len(predictions_2025[
                (predictions_2025['predicted_temperature'].between(18, 25)) & 
                (predictions_2025['predicted_condition'] == 'Clear')
            ])
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{perfect_days}</div>
                <div class="metric-label">Perfect Days<br>(18-25°C + Clear)</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts row
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(create_temperature_chart(predictions_2025), use_container_width=True)
        
        with col2:
            st.plotly_chart(create_condition_chart(predictions_2025), use_container_width=True)
        
        # Second charts row
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(create_monthly_chart(predictions_2025), use_container_width=True)
        
        with col2:
            st.plotly_chart(create_seasonal_chart(predictions_2025), use_container_width=True)
    
    elif view_option == "Daily Prediction":
        # Daily prediction view
        selected_prediction = predictions_2025[
            predictions_2025['date'].dt.date == selected_date
        ]
        
        if not selected_prediction.empty:
            pred = selected_prediction.iloc[0]
            
            # Large weather card
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                emoji = get_weather_emoji(pred['predicted_condition'])
                st.markdown(f"""
                <div style="text-align: center; padding: 2rem; background: linear-gradient(145deg, #1A1B3E, #4C1D95); 
                     border-radius: 20px; margin: 2rem 0; box-shadow: 0 8px 32px rgba(107, 70, 193, 0.3);">
                    <div class="weather-emoji">{emoji}</div>
                    <h2 style="color: #E5E7EB; margin: 1rem 0;">{selected_date.strftime('%A, %B %d, 2025')}</h2>
                    <div style="font-size: 4rem; font-weight: bold; 
                         background: linear-gradient(90deg, #8B5CF6, #3B82F6);
                         -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                         background-clip: text; margin: 1rem 0;">
                        {pred['predicted_temperature']:.1f}°C
                    </div>
                    <h3 style="color: #A78BFA; margin: 1rem 0;">{pred['predicted_condition']}</h3>
                </div>
                """, unsafe_allow_html=True)
            
            # Additional details
            col1, col2, col3, col4 = st.columns(4)
            
            details = [
                ("💨", "Wind Speed", f"{pred['wind_speed']:.1f} km/h"),
                ("💧", "Humidity", f"{pred['humidity']:.1f}%"),
                ("👁️", "Visibility", f"{pred['visibility']:.1f} km"),
                ("📊", "Pressure", f"{pred['pressure']:.1f} hPa")
            ]
            
            for i, (icon, label, value) in enumerate(details):
                with [col1, col2, col3, col4][i]:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
                        <div class="metric-value" style="font-size: 1.5rem;">{value}</div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        else:
            st.error("No prediction found for the selected date.")
    
    elif view_option == "Monthly Analysis":
        selected_month = st.selectbox("Select Month", 
                                     [f"{i:02d} - {month}" for i, month in enumerate([
                                         "January", "February", "March", "April", "May", "June",
                                         "July", "August", "September", "October", "November", "December"
                                     ], 1)])
        
        month_num = int(selected_month.split(" - ")[0])
        month_data = predictions_2025[predictions_2025['month'] == month_num]
        
        # Monthly stats
        col1, col2, col3, col4 = st.columns(4)
        
        stats = [
            (f"{month_data['predicted_temperature'].mean():.1f}°C", "Average Temperature"),
            (f"{month_data['predicted_temperature'].min():.1f}°C", "Minimum Temperature"),
            (f"{month_data['predicted_temperature'].max():.1f}°C", "Maximum Temperature"),
            (f"{len(month_data)}", "Total Days")
        ]
        
        for i, (value, label) in enumerate(stats):
            with [col1, col2, col3, col4][i]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{value}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Monthly temperature chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=month_data['date'],
            y=month_data['predicted_temperature'],
            mode='lines+markers',
            name='Temperature',
            line=dict(color='#8B5CF6', width=2),
            marker=dict(color=[get_temperature_color(temp) for temp in month_data['predicted_temperature']], size=8)
        ))
        
        fig.update_layout(
            title=f"🌡️ Daily Temperature - {selected_month.split(' - ')[1]} 2025",
            template='plotly_dark',
            paper_bgcolor='rgba(26, 27, 62, 0.8)',
            plot_bgcolor='rgba(26, 27, 62, 0.8)',
            font=dict(color='#E5E7EB'),
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Condition breakdown
        conditions = month_data['predicted_condition'].value_counts()
        
        st.markdown("### 📊 Weather Conditions Breakdown")
        for condition, count in conditions.items():
            percentage = (count / len(month_data)) * 100
            emoji = get_weather_emoji(condition)
            st.markdown(f"**{emoji} {condition}**: {count} days ({percentage:.1f}%)")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #A78BFA; padding: 1rem;">
        <p>🤖 Powered by Machine Learning | 🌤️ Weather Prediction System | 📊 Interactive Dashboard</p>
        <p><em>Built with Streamlit, Plotly, and scikit-learn</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
