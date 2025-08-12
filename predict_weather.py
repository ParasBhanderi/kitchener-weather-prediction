#!/usr/bin/env python3
"""
Interactive Weather Prediction for Kitchener, Ontario
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class WeatherPredictor:
    def __init__(self):
        self.temp_model = None
        self.condition_model = None
        self.feature_cols = None
        self.load_models()
    
    def load_models(self):
        """Load and train the weather prediction models"""
        print("Loading weather data and training models...")
        
        # Load data
        df = pd.read_csv('kitchener_weather_data.csv')
        
        # Add seasonal feature
        df['season'] = df['month'].apply(lambda x: 0 if x in [12,1,2] else 
                                                 1 if x in [3,4,5] else 
                                                 2 if x in [6,7,8] else 3)
        
        # Features
        self.feature_cols = ['humidity', 'pressure', 'wind_speed', 'cloud_cover', 
                           'uv_index', 'visibility', 'month', 'day_of_year', 
                           'is_weekend', 'season']
        
        # Train temperature model
        X_temp = df[self.feature_cols]
        y_temp = df['temperature']
        X_train, X_test, y_train, y_test = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)
        
        self.temp_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.temp_model.fit(X_train, y_train)
        
        # Train condition model
        X_cond = df[self.feature_cols + ['temperature']]
        y_cond = df['condition']
        X_train, X_test, y_train, y_test = train_test_split(X_cond, y_cond, test_size=0.2, random_state=42)
        
        self.condition_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.condition_model.fit(X_train, y_train)
        
        print("Models trained successfully!")
    
    def predict_weather(self, inputs):
        """Predict weather based on input features"""
        # Predict temperature
        temp_input = np.array(inputs).reshape(1, -1)
        predicted_temp = self.temp_model.predict(temp_input)[0]
        
        # Predict condition (include predicted temperature)
        cond_input = np.append(inputs, predicted_temp).reshape(1, -1)
        predicted_condition = self.condition_model.predict(cond_input)[0]
        
        return predicted_temp, predicted_condition
    
    def get_user_input(self):
        """Get weather input from user"""
        print("\n=== Enter Weather Conditions ===")
        
        try:
            humidity = float(input("Humidity (20-100%): "))
            pressure = float(input("Pressure (980-1050 hPa): "))
            wind_speed = float(input("Wind Speed (0-40 km/h): "))
            cloud_cover = float(input("Cloud Cover (0-100%): "))
            uv_index = float(input("UV Index (0-12): "))
            visibility = float(input("Visibility (1-30 km): "))
            month = int(input("Month (1-12): "))
            day_of_year = int(input("Day of Year (1-365): "))
            is_weekend = int(input("Weekend? (0=No, 1=Yes): "))
            
            # Calculate season from month
            if month in [12, 1, 2]:
                season = 0  # Winter
            elif month in [3, 4, 5]:
                season = 1  # Spring  
            elif month in [6, 7, 8]:
                season = 2  # Summer
            else:
                season = 3  # Fall
            
            return [humidity, pressure, wind_speed, cloud_cover, uv_index, 
                   visibility, month, day_of_year, is_weekend, season]
                   
        except ValueError:
            print("Invalid input! Please enter numeric values.")
            return None
    
    def run_interactive(self):
        """Run interactive prediction loop"""
        print("🌤️  Kitchener Weather Predictor 🌤️")
        print("Predict temperature and weather conditions for Kitchener, Ontario")
        
        while True:
            print("\n" + "="*50)
            
            choice = input("\nChoose an option:\n1. Enter custom conditions\n2. Use preset scenarios\n3. Exit\nChoice (1-3): ")
            
            if choice == '3':
                print("Thanks for using the Weather Predictor! 🌈")
                break
                
            elif choice == '2':
                self.run_presets()
                
            elif choice == '1':
                inputs = self.get_user_input()
                if inputs:
                    temp, condition = self.predict_weather(inputs)
                    
                    print(f"\n🌡️  Weather Prediction for Kitchener:")
                    print(f"   Temperature: {temp:.1f}°C")
                    print(f"   Condition: {condition}")
                    
                    # Add context based on temperature
                    if temp < -10:
                        print("   ❄️  Very cold! Bundle up!")
                    elif temp < 0:
                        print("   🧊  Cold! Wear warm clothes.")
                    elif temp < 10:
                        print("   🧥  Cool weather. Light jacket recommended.")
                    elif temp < 20:
                        print("   👕  Mild weather. Comfortable!")
                    elif temp < 30:
                        print("   ☀️  Warm and pleasant!")
                    else:
                        print("   🔥  Hot! Stay hydrated and cool!")
            
            else:
                print("Invalid choice! Please enter 1, 2, or 3.")
    
    def run_presets(self):
        """Run preset weather scenarios"""
        presets = {
            "1": {
                "name": "Sunny Summer Day",
                "values": [60, 1015, 10, 20, 8, 25, 7, 200, 1, 2],
                "description": "Low humidity, clear skies, light wind"
            },
            "2": {
                "name": "Cold Winter Day", 
                "values": [85, 1020, 20, 90, 1, 8, 1, 20, 0, 0],
                "description": "High humidity, overcast, strong wind"
            },
            "3": {
                "name": "Mild Spring Day",
                "values": [70, 1010, 15, 50, 5, 18, 4, 100, 0, 1],
                "description": "Moderate conditions, partly cloudy"
            },
            "4": {
                "name": "Rainy Fall Day",
                "values": [90, 1005, 25, 95, 2, 5, 10, 280, 1, 3],
                "description": "High humidity, overcast, poor visibility"
            }
        }
        
        print("\n=== Preset Scenarios ===")
        for key, preset in presets.items():
            print(f"{key}. {preset['name']} - {preset['description']}")
        
        choice = input("\nSelect scenario (1-4): ")
        
        if choice in presets:
            preset = presets[choice]
            temp, condition = self.predict_weather(preset["values"])
            
            print(f"\n🌟 Scenario: {preset['name']}")
            print(f"   {preset['description']}")
            print(f"   Predicted Temperature: {temp:.1f}°C")
            print(f"   Predicted Condition: {condition}")
        else:
            print("Invalid choice!")

def main():
    predictor = WeatherPredictor()
    predictor.run_interactive()

if __name__ == "__main__":
    main()
