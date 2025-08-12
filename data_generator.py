import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_kitchener_weather_data(start_date='2020-01-01', end_date='2024-08-01', filename='kitchener_weather_data.csv'):
    """
    Generate realistic weather data for Kitchener, Ontario, Canada
    """
    # Convert string dates to datetime objects
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    # Generate date range
    date_range = pd.date_range(start=start, end=end, freq='D')
    
    weather_data = []
    
    for date in date_range:
        # Seasonal patterns for Kitchener
        day_of_year = date.timetuple().tm_yday
        
        # Temperature patterns (Celsius) - Kitchener has cold winters and warm summers
        base_temp = 10 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        temperature = base_temp + np.random.normal(0, 5)
        
        # Humidity patterns (%)
        humidity = 60 + 20 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 10)
        humidity = max(20, min(100, humidity))  # Clamp between 20-100%
        
        # Pressure patterns (hPa)
        pressure = 1013 + 10 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 8)
        
        # Wind speed (km/h)
        wind_speed = 15 + 5 * np.sin(2 * np.pi * (day_of_year - 30) / 365) + np.random.exponential(3)
        wind_speed = max(0, min(60, wind_speed))  # Clamp wind speed
        
        # Cloud cover (%)
        cloud_cover = 50 + 20 * np.sin(2 * np.pi * (day_of_year - 150) / 365) + np.random.normal(0, 15)
        cloud_cover = max(0, min(100, cloud_cover))
        
        # UV Index (0-11+)
        uv_index = max(0, 6 + 4 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 1))
        
        # Visibility (km)
        visibility = 20 + np.random.normal(0, 5)
        visibility = max(1, min(30, visibility))
        
        # Precipitation (mm) - influenced by season and humidity
        precip_prob = (humidity / 100) * (cloud_cover / 100) * 0.3
        if np.random.random() < precip_prob:
            precipitation = np.random.exponential(5)
        else:
            precipitation = 0
        
        # Weather condition based on other factors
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
            'is_weekend': 1 if date.weekday() >= 5 else 0
        })
    
    # Create DataFrame
    df = pd.DataFrame(weather_data)
    
    # Save to CSV
    df.to_csv(filename, index=False)
    print(f"Generated weather data saved to {filename}")
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    return df

if __name__ == "__main__":
    # Generate the dataset
    df = generate_kitchener_weather_data()
    
    # Display basic statistics
    print("\nDataset Info:")
    print(df.info())
    print("\nFirst few rows:")
    print(df.head())
    print("\nWeather condition distribution:")
    print(df['condition'].value_counts())
