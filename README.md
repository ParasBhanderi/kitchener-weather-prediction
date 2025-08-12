# Kitchener Weather Prediction Project

A machine learning project that predicts weather conditions for Kitchener, Ontario, Canada using scikit-learn.

## 🌤️ Project Overview

This project demonstrates the application of various machine learning algorithms to predict:
- **Temperature** (regression problem)
- **Weather Conditions** (classification problem: Clear, Cloudy, Rain, Snow, etc.)

### Key Features
- Realistic weather data generation based on Kitchener's climate patterns
- Multiple ML models comparison (Random Forest, Linear Regression, SVM)
- Feature engineering with seasonal and temporal patterns
- Interactive prediction system
- Comprehensive data visualization and analysis

## 📋 Prerequisites

- Python 3.8+
- pip package manager

## 🚀 Installation

1. **Clone or download the project files**
2. **Navigate to the project directory**
   ```bash
   cd kitchener-weather-prediction
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

## 📁 Project Structure

```
kitchener-weather-prediction/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── data_generator.py                  # Weather data generation script
├── weather_predictor.py               # Main ML model implementation  
├── demo.py                           # Non-interactive demo version
├── predict_weather.py                # Interactive prediction tool
├── predict_2025.py                   # Generate 2025 weather predictions
├── query_2025.py                     # Query specific dates in 2025
├── Weather_Prediction_Analysis.ipynb # Jupyter notebook for analysis
├── kitchener_weather_data.csv        # Historical weather data (2020-2024)
├── kitchener_weather_extended.csv    # Extended data (2020-2025)
├── kitchener_2025_predictions.csv    # Complete 2025 predictions
└── *.png                             # Generated visualizations
```

## 🏃‍♂️ Quick Start

### Option 1: Run the Complete Analysis
```bash
python weather_predictor.py
```

### Option 2: Generate Data and Run Custom Analysis
```python
from data_generator import generate_kitchener_weather_data
from weather_predictor import KitchenerWeatherPredictor

# Generate weather data
df = generate_kitchener_weather_data()

# Initialize and run predictor
predictor = KitchenerWeatherPredictor()
predictor.run_complete_analysis()
```

### Option 3: Generate 2025 Weather Predictions
```bash
python3 predict_2025.py
```

### Option 4: Query Specific Dates in 2025
```bash
# Query a specific date
python3 query_2025.py 2025-07-04

# Interactive query system
python3 query_2025.py
```

### Option 5: Interactive Web Dashboard 🆕
```bash
# Launch the modern dashboard
python3 run_dashboard.py

# Or manually
streamlit run dashboard.py
```

### Option 6: Jupyter Notebook
```bash
jupyter notebook Weather_Prediction_Analysis.ipynb
```

## 🔬 Models and Algorithms

### Temperature Prediction (Regression)
- **Random Forest Regressor** ⭐ (Best Performance)
- **Linear Regression**
- **Support Vector Regression (SVR)**

### Weather Condition Classification
- **Random Forest Classifier** ⭐ (Best Performance)
- **Logistic Regression**
- **Support Vector Classifier (SVC)**

## 📊 Features Used

| Feature | Description | Type |
|---------|-------------|------|
| Humidity | Relative humidity (%) | Numerical |
| Pressure | Atmospheric pressure (hPa) | Numerical |
| Wind Speed | Wind speed (km/h) | Numerical |
| Cloud Cover | Cloud coverage (%) | Numerical |
| UV Index | UV radiation index | Numerical |
| Visibility | Visibility distance (km) | Numerical |
| Month | Month of the year (1-12) | Numerical |
| Day of Year | Day within the year (1-365) | Numerical |
| Is Weekend | Weekend indicator (0/1) | Binary |
| Season | Season indicator (0-3) | Categorical |

## 🎯 Model Performance

### Temperature Prediction
- **Random Forest**: RMSE ~3-5°C, R² ~0.85-0.95
- **Linear Regression**: RMSE ~4-6°C, R² ~0.75-0.85
- **SVR**: RMSE ~4-7°C, R² ~0.70-0.80

### Weather Condition Classification
- **Random Forest**: Accuracy ~80-90%
- **Logistic Regression**: Accuracy ~70-80%
- **SVC**: Accuracy ~75-85%

## 🌡️ Example Predictions

```python
# Summer day prediction
summer_conditions = {
    'humidity': 65.0,
    'pressure': 1015.0,
    'wind_speed': 12.0,
    'cloud_cover': 30.0,
    'uv_index': 7.0,
    'visibility': 20.0,
    'month': 7,
    'day_of_year': 200,
    'is_weekend': 1,
    'season': 2
}

prediction = predictor.predict_weather(summer_conditions)
# Output: Temperature: 23.4°C, Condition: Clear
```

## 🔮 2025 Weather Predictions

The project includes complete weather predictions for Kitchener throughout 2025:

### 📊 2025 Quick Stats
- **365 daily predictions** from January 1 to December 31, 2025
- **Average Temperature**: 10.1°C
- **Warmest Month**: June (24.4°C average)
- **Coldest Month**: December (-4.6°C average)
- **Most Common Condition**: Partly Cloudy (68.8% of days)
- **Hottest Day**: June 7, 2025 (28.5°C)
- **Coldest Day**: December 26, 2025 (-7.7°C)
- **Perfect Days** (18-25°C + Clear): 12 days

### 🗓️ Monthly 2025 Forecast Summary
| Month | Avg Temp | Min Temp | Max Temp | Top Condition |
|-------|----------|----------|----------|--------------|
| Jan   | -2.6°C   | -5.8°C   | 1.3°C    | Partly Cloudy |
| Feb   | 1.8°C    | -1.6°C   | 5.6°C    | Partly Cloudy |
| Mar   | 8.3°C    | 1.8°C    | 17.8°C   | Partly Cloudy |
| Apr   | 16.1°C   | 10.4°C   | 21.4°C   | Partly Cloudy |
| May   | 22.2°C   | 18.1°C   | 26.6°C   | Partly Cloudy |
| Jun   | 24.4°C   | 20.8°C   | 28.5°C   | Partly Cloudy |
| Jul   | 23.4°C   | 17.8°C   | 27.7°C   | Partly Cloudy |
| Aug   | 18.6°C   | 13.4°C   | 24.6°C   | Cloudy |
| Sep   | 11.1°C   | 5.8°C    | 17.3°C   | Partly Cloudy |
| Oct   | 3.9°C    | -1.0°C   | 8.6°C    | Partly Cloudy |
| Nov   | -2.3°C   | -4.3°C   | 0.4°C    | Partly Cloudy |
| Dec   | -4.6°C   | -7.7°C   | -1.1°C   | Partly Cloudy |

### 🎯 Query Any Date in 2025
```bash
# Check weather for July 4th, 2025 (Canada Day Weekend!)
python3 query_2025.py 2025-07-04
# Output: Friday, July 04, 2025 - 25.8°C, Partly Cloudy

# Check Christmas Day weather
python3 query_2025.py 2025-12-25  
# Output: Thursday, December 25, 2025 - -5.4°C, Partly Cloudy
```

## 🔥 Interactive Web Dashboard

### 🎆 Modern Dark Purple/Blue Theme
Experience weather prediction through a stunning interactive web interface featuring:

#### 📊 Dashboard Features
- **📏 Overview Dashboard**: Real-time metrics, interactive charts, key statistics
- **📅 Daily Predictions**: Detailed forecasts with animated weather icons
- **📈 Monthly Analysis**: Month-by-month breakdowns and trends
- **🌡️ Seasonal Trends**: Seasonal temperature comparisons and patterns
- **🌈 Beautiful Design**: Dark purple/blue gradient theme with smooth animations

#### 🚀 Quick Dashboard Launch
```bash
# One-command launch (auto-installs dependencies)
python3 run_dashboard.py

# Manual launch
streamlit run dashboard.py
```

#### 🎨 Dashboard Screenshots
![Dashboard Preview](dashboard_preview.png)
![Dashboard Features](dashboard_features.png)

#### 🛠️ Dashboard Controls
- **Date Selector**: Pick any date in 2025 for detailed predictions
- **View Options**: Switch between Overview, Daily, Monthly, and Seasonal views
- **Interactive Charts**: Hover, zoom, and explore weather data
- **Responsive Design**: Works on desktop, tablet, and mobile

## 📊 Generated Visualizations

The project creates several insightful visualizations:
- Temperature trends over time
- Seasonal temperature patterns
- Weather condition distribution
- Feature correlation heatmap
- Precipitation vs temperature scatter plot

## 🔧 Customization

### Modify Data Generation
Edit `data_generator.py` to:
- Change date ranges
- Adjust seasonal patterns
- Add new weather features
- Modify climate characteristics

### Add New Models
Extend `weather_predictor.py` to include:
- Gradient Boosting models
- Neural networks
- Time series models (ARIMA, LSTM)
- Ensemble methods

### Custom Features
Add new features in the `prepare_features()` method:
- Weather lag features
- Moving averages
- Seasonal decomposition components

## 🚀 Advanced Usage

### Cross-Validation
```python
from sklearn.model_selection import cross_val_score

# Evaluate model with cross-validation
scores = cross_val_score(predictor.temperature_model, X, y, cv=5)
print(f"CV Score: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
```

### Hyperparameter Tuning
```python
from sklearn.model_selection import GridSearchCV

# Random Forest hyperparameter tuning
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestRegressor(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
```

## 🌍 Real Weather Data Integration

To use real weather data instead of synthetic data:

1. **Weather APIs**: OpenWeatherMap, WeatherAPI, Environment Canada
2. **Data Format**: Ensure columns match the expected format
3. **Historical Data**: Use services like Visual Crossing or NOAA

```python
# Example API integration (pseudo-code)
import requests

def fetch_kitchener_weather():
    api_key = "your_api_key"
    url = f"https://api.openweathermap.org/data/2.5/weather?q=Kitchener,CA&appid={api_key}"
    response = requests.get(url)
    return response.json()
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Real-time weather data integration
- Additional ML models
- Better feature engineering
- Web interface development
- Mobile app integration

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Weather patterns based on Environment and Climate Change Canada data
- Scikit-learn community for excellent ML tools
- Kitchener-Waterloo region for climate inspiration

## 📞 Support

For questions or issues:
1. Check the existing documentation
2. Review the Jupyter notebook examples
3. Examine the code comments
4. Test with the provided examples

---

**Happy Weather Predicting! 🌈**
