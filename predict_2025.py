#!/usr/bin/env python3
"""
Weather Prediction for Kitchener 2025
Generate and predict weather conditions for the entire year 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def generate_extended_weather_data():
    """Generate weather data from 2020 to end of 2025"""
    print("Generating extended weather data (2020-2025)...")
    
    start = datetime(2020, 1, 1)
    end = datetime(2025, 12, 31)
    
    date_range = pd.date_range(start=start, end=end, freq='D')
    weather_data = []
    
    for date in date_range:
        day_of_year = date.timetuple().tm_yday
        
        # Temperature patterns for Kitchener
        base_temp = 10 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        temperature = base_temp + np.random.normal(0, 5)
        
        # Humidity patterns
        humidity = 60 + 20 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 10)
        humidity = max(20, min(100, humidity))
        
        # Pressure patterns
        pressure = 1013 + 10 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 8)
        
        # Wind speed
        wind_speed = 15 + 5 * np.sin(2 * np.pi * (day_of_year - 30) / 365) + np.random.exponential(3)
        wind_speed = max(0, min(60, wind_speed))
        
        # Cloud cover
        cloud_cover = 50 + 20 * np.sin(2 * np.pi * (day_of_year - 150) / 365) + np.random.normal(0, 15)
        cloud_cover = max(0, min(100, cloud_cover))
        
        # UV Index
        uv_index = max(0, 6 + 4 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 1))
        
        # Visibility
        visibility = 20 + np.random.normal(0, 5)
        visibility = max(1, min(30, visibility))
        
        # Precipitation
        precip_prob = (humidity / 100) * (cloud_cover / 100) * 0.3
        if np.random.random() < precip_prob:
            precipitation = np.random.exponential(5)
        else:
            precipitation = 0
        
        # Weather condition
        if precipitation > 10:
            if temperature < 0:
                condition = 'Snow'
            elif temperature < 5:
                condition = 'Sleet'
            else:
                condition = 'Rain'
        elif cloud_cover > 70:
            condition = 'Cloudy'
        elif cloud_cover > 30:
            condition = 'Partly Cloudy'
        else:
            condition = 'Clear'
        
        # Season calculation
        if date.month in [12, 1, 2]:
            season = 0  # Winter
        elif date.month in [3, 4, 5]:
            season = 1  # Spring
        elif date.month in [6, 7, 8]:
            season = 2  # Summer
        else:
            season = 3  # Fall
        
        weather_data.append({
            'date': date.strftime('%Y-%m-%d'),
            'temperature': round(temperature, 1),
            'humidity': round(humidity, 1),
            'pressure': round(pressure, 1),
            'wind_speed': round(wind_speed, 1),
            'cloud_cover': round(cloud_cover, 1),
            'uv_index': round(uv_index, 1),
            'visibility': round(visibility, 1),
            'precipitation': round(precipitation, 1),
            'condition': condition,
            'month': date.month,
            'day_of_year': day_of_year,
            'is_weekend': 1 if date.weekday() >= 5 else 0,
            'season': season,
            'year': date.year
        })
    
    df = pd.DataFrame(weather_data)
    df.to_csv('kitchener_weather_extended.csv', index=False)
    
    print(f"Extended dataset created: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    return df

def train_models_on_historical_data(df):
    """Train models on 2020-2024 data"""
    print("\nTraining models on historical data (2020-2024)...")
    
    # Use only historical data for training (2020-2024)
    historical_data = df[df['year'] < 2025].copy()
    
    print(f"Training data shape: {historical_data.shape}")
    
    feature_cols = ['humidity', 'pressure', 'wind_speed', 'cloud_cover', 
                   'uv_index', 'visibility', 'month', 'day_of_year', 
                   'is_weekend', 'season']
    
    # Train temperature model
    X_temp = historical_data[feature_cols]
    y_temp = historical_data['temperature']
    
    temp_model = RandomForestRegressor(n_estimators=100, random_state=42)
    temp_model.fit(X_temp, y_temp)
    
    # Train condition model
    X_cond = historical_data[feature_cols + ['temperature']]
    y_cond = historical_data['condition']
    
    condition_model = RandomForestClassifier(n_estimators=100, random_state=42)
    condition_model.fit(X_cond, y_cond)
    
    print("Models trained successfully!")
    return temp_model, condition_model, feature_cols

def predict_2025_weather(df, temp_model, condition_model, feature_cols):
    """Generate predictions for 2025 weather"""
    print("\nGenerating 2025 weather predictions...")
    
    # Get 2025 data
    data_2025 = df[df['year'] == 2025].copy()
    
    # Predict temperatures for 2025
    X_2025 = data_2025[feature_cols]
    predicted_temps = temp_model.predict(X_2025)
    
    # Predict conditions for 2025 (using predicted temperatures)
    X_2025_with_temp = data_2025[feature_cols].copy()
    X_2025_with_temp['temperature'] = predicted_temps
    predicted_conditions = condition_model.predict(X_2025_with_temp)
    
    # Create predictions dataframe
    predictions_2025 = data_2025.copy()
    predictions_2025['predicted_temperature'] = predicted_temps
    predictions_2025['predicted_condition'] = predicted_conditions
    
    # Calculate differences from original synthetic data
    predictions_2025['temp_difference'] = predictions_2025['predicted_temperature'] - predictions_2025['temperature']
    
    # Save predictions
    predictions_2025.to_csv('kitchener_2025_predictions.csv', index=False)
    
    print(f"2025 predictions generated: {len(predictions_2025)} days")
    return predictions_2025

def analyze_2025_predictions(predictions_2025):
    """Analyze and visualize 2025 predictions"""
    print("\n=== 2025 Weather Predictions Analysis ===")
    
    # Monthly statistics
    monthly_stats = predictions_2025.groupby('month').agg({
        'predicted_temperature': ['mean', 'min', 'max'],
        'predicted_condition': lambda x: x.mode()[0]  # Most common condition
    }).round(1)
    
    print("\nMonthly Temperature Statistics for 2025:")
    print("Month | Avg Temp | Min Temp | Max Temp | Most Common Condition")
    print("-" * 60)
    
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    for i in range(1, 13):
        month_data = predictions_2025[predictions_2025['month'] == i]
        avg_temp = month_data['predicted_temperature'].mean()
        min_temp = month_data['predicted_temperature'].min()
        max_temp = month_data['predicted_temperature'].max()
        common_condition = month_data['predicted_condition'].mode()[0]
        
        print(f"{month_names[i-1]:>5} | {avg_temp:>8.1f} | {min_temp:>8.1f} | {max_temp:>8.1f} | {common_condition}")
    
    # Seasonal breakdown
    print("\n2025 Weather Condition Distribution:")
    condition_counts = predictions_2025['predicted_condition'].value_counts()
    for condition, count in condition_counts.items():
        percentage = (count / len(predictions_2025)) * 100
        print(f"{condition:>15}: {count:>3} days ({percentage:>5.1f}%)")
    
    # Extreme weather days
    hot_days = len(predictions_2025[predictions_2025['predicted_temperature'] > 25])
    cold_days = len(predictions_2025[predictions_2025['predicted_temperature'] < -10])
    
    print(f"\nExtreme Weather in 2025:")
    print(f"Hot days (>25°C): {hot_days} days")
    print(f"Very cold days (<-10°C): {cold_days} days")
    
    return monthly_stats

def create_2025_visualizations(predictions_2025):
    """Create visualizations for 2025 predictions"""
    print("\nCreating 2025 weather visualizations...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Temperature throughout 2025
    predictions_2025['date_parsed'] = pd.to_datetime(predictions_2025['date'])
    axes[0, 0].plot(predictions_2025['date_parsed'], predictions_2025['predicted_temperature'], 
                   alpha=0.8, linewidth=0.8, color='red')
    axes[0, 0].set_title('Predicted Temperature Throughout 2025')
    axes[0, 0].set_ylabel('Temperature (°C)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Monthly average temperatures
    monthly_temps = predictions_2025.groupby('month')['predicted_temperature'].mean()
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    axes[0, 1].bar(range(1, 13), monthly_temps.values, color='skyblue', edgecolor='navy')
    axes[0, 1].set_title('Average Monthly Temperature - 2025')
    axes[0, 1].set_xlabel('Month')
    axes[0, 1].set_ylabel('Temperature (°C)')
    axes[0, 1].set_xticks(range(1, 13))
    axes[0, 1].set_xticklabels(month_names)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Temperature distribution
    axes[0, 2].hist(predictions_2025['predicted_temperature'], bins=30, 
                   alpha=0.7, color='orange', edgecolor='black')
    axes[0, 2].set_title('2025 Temperature Distribution')
    axes[0, 2].set_xlabel('Temperature (°C)')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Weather conditions pie chart
    condition_counts = predictions_2025['predicted_condition'].value_counts()
    axes[1, 0].pie(condition_counts.values, labels=condition_counts.index, 
                  autopct='%1.1f%%', startangle=90)
    axes[1, 0].set_title('2025 Weather Conditions Distribution')
    
    # Seasonal temperature comparison
    seasonal_temps = predictions_2025.groupby('season')['predicted_temperature'].mean()
    season_names = ['Winter', 'Spring', 'Summer', 'Fall']
    axes[1, 1].bar(range(4), seasonal_temps.values, 
                  color=['lightblue', 'lightgreen', 'yellow', 'orange'],
                  edgecolor='black')
    axes[1, 1].set_title('Average Seasonal Temperature - 2025')
    axes[1, 1].set_xlabel('Season')
    axes[1, 1].set_ylabel('Temperature (°C)')
    axes[1, 1].set_xticks(range(4))
    axes[1, 1].set_xticklabels(season_names)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Daily temperature range (min/max by month)
    monthly_min = predictions_2025.groupby('month')['predicted_temperature'].min()
    monthly_max = predictions_2025.groupby('month')['predicted_temperature'].max()
    
    axes[1, 2].plot(range(1, 13), monthly_max.values, 'r-o', label='Max Temp', linewidth=2)
    axes[1, 2].plot(range(1, 13), monthly_temps.values, 'g-o', label='Avg Temp', linewidth=2)
    axes[1, 2].plot(range(1, 13), monthly_min.values, 'b-o', label='Min Temp', linewidth=2)
    axes[1, 2].fill_between(range(1, 13), monthly_min.values, monthly_max.values, alpha=0.2)
    axes[1, 2].set_title('2025 Monthly Temperature Range')
    axes[1, 2].set_xlabel('Month')
    axes[1, 2].set_ylabel('Temperature (°C)')
    axes[1, 2].set_xticks(range(1, 13))
    axes[1, 2].set_xticklabels(month_names)
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('kitchener_2025_predictions.png', dpi=300, bbox_inches='tight')
    print("2025 predictions visualization saved as 'kitchener_2025_predictions.png'")

def highlight_interesting_days_2025(predictions_2025):
    """Highlight interesting weather days in 2025"""
    print("\n=== Notable Weather Days in 2025 ===")
    
    # Hottest and coldest days
    hottest_day = predictions_2025.loc[predictions_2025['predicted_temperature'].idxmax()]
    coldest_day = predictions_2025.loc[predictions_2025['predicted_temperature'].idxmin()]
    
    print(f"\n🔥 Hottest Day: {hottest_day['date']}")
    print(f"   Temperature: {hottest_day['predicted_temperature']:.1f}°C")
    print(f"   Condition: {hottest_day['predicted_condition']}")
    
    print(f"\n❄️  Coldest Day: {coldest_day['date']}")
    print(f"   Temperature: {coldest_day['predicted_temperature']:.1f}°C")
    print(f"   Condition: {coldest_day['predicted_condition']}")
    
    # Perfect days (comfortable temperature + clear skies)
    perfect_days = predictions_2025[
        (predictions_2025['predicted_temperature'].between(18, 25)) & 
        (predictions_2025['predicted_condition'] == 'Clear')
    ]
    
    print(f"\n☀️  Perfect Days (18-25°C + Clear): {len(perfect_days)} days")
    if len(perfect_days) > 0:
        print("   Sample perfect days:")
        for _, day in perfect_days.head(5).iterrows():
            print(f"   {day['date']}: {day['predicted_temperature']:.1f}°C, {day['predicted_condition']}")
    
    # Rainy days
    rainy_days = predictions_2025[predictions_2025['predicted_condition'] == 'Rain']
    snowy_days = predictions_2025[predictions_2025['predicted_condition'] == 'Snow']
    
    print(f"\n🌧️  Rainy Days: {len(rainy_days)} days")
    print(f"❄️  Snowy Days: {len(snowy_days)} days")
    
    # Monthly perfect day distribution
    if len(perfect_days) > 0:
        print(f"\nPerfect Days by Month:")
        perfect_monthly = perfect_days.groupby('month').size()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        for month, count in perfect_monthly.items():
            print(f"   {month_names[month-1]}: {count} days")

def main():
    """Main function for 2025 weather prediction"""
    print("🌤️  Kitchener Weather Prediction for 2025 🌤️")
    print("="*50)
    
    # Generate extended weather data
    df = generate_extended_weather_data()
    
    # Train models on historical data
    temp_model, condition_model, feature_cols = train_models_on_historical_data(df)
    
    # Generate 2025 predictions
    predictions_2025 = predict_2025_weather(df, temp_model, condition_model, feature_cols)
    
    # Analyze predictions
    monthly_stats = analyze_2025_predictions(predictions_2025)
    
    # Create visualizations
    create_2025_visualizations(predictions_2025)
    
    # Highlight interesting days
    highlight_interesting_days_2025(predictions_2025)
    
    print(f"\n=== Summary ===")
    print(f"✅ Generated complete weather predictions for 2025")
    print(f"✅ Trained models on 5 years of historical data (2020-2024)")
    print(f"✅ Created 365 daily predictions for Kitchener in 2025")
    print(f"✅ Saved predictions to 'kitchener_2025_predictions.csv'")
    print(f"✅ Generated comprehensive visualizations")
    
    print(f"\n📊 Quick 2025 Stats:")
    print(f"   Average Temperature: {predictions_2025['predicted_temperature'].mean():.1f}°C")
    print(f"   Warmest Month: {predictions_2025.groupby('month')['predicted_temperature'].mean().idxmax()}")
    print(f"   Most Common Condition: {predictions_2025['predicted_condition'].mode()[0]}")
    
    return predictions_2025

if __name__ == "__main__":
    main()
