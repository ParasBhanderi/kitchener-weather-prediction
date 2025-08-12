import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def demo_weather_prediction():
    """
    Demo of Kitchener weather prediction using scikit-learn
    """
    print("=== Kitchener Weather Prediction Demo ===\n")
    
    # Load the generated weather data
    print("Loading weather data...")
    df = pd.read_csv('kitchener_weather_data.csv')
    df['date'] = pd.to_datetime(df['date'])
    
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Display basic info
    print("\nWeather conditions distribution:")
    print(df['condition'].value_counts())
    
    print("\nBasic statistics:")
    print(df[['temperature', 'humidity', 'pressure', 'wind_speed']].describe())
    
    # Feature preparation
    print("\nPreparing features...")
    
    # Add seasonal feature
    df['season'] = df['month'].apply(lambda x: 0 if x in [12,1,2] else 
                                             1 if x in [3,4,5] else 
                                             2 if x in [6,7,8] else 3)
    
    # Features for modeling
    feature_cols = ['humidity', 'pressure', 'wind_speed', 'cloud_cover', 
                   'uv_index', 'visibility', 'month', 'day_of_year', 
                   'is_weekend', 'season']
    
    # Train temperature prediction model
    print("\n=== Temperature Prediction ===")
    X_temp = df[feature_cols]
    y_temp = df['temperature']
    
    X_train, X_test, y_train, y_test = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)
    
    # Random Forest for temperature
    rf_temp = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_temp.fit(X_train, y_train)
    
    y_pred = rf_temp.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"Random Forest Temperature Model:")
    print(f"  RMSE: {rmse:.2f}°C")
    print(f"  R²: {r2:.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_temp.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 5 Most Important Features:")
    for idx, row in feature_importance.head().iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    # Train weather condition classification model
    print("\n=== Weather Condition Classification ===")
    X_cond = df[feature_cols + ['temperature']]
    y_cond = df['condition']
    
    X_train, X_test, y_train, y_test = train_test_split(X_cond, y_cond, test_size=0.2, random_state=42)
    
    # Random Forest for conditions
    rf_cond = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_cond.fit(X_train, y_train)
    
    accuracy = rf_cond.score(X_test, y_test)
    print(f"Random Forest Classification Accuracy: {accuracy:.4f}")
    
    # Test predictions
    print("\n=== Example Predictions ===")
    
    test_scenarios = [
        {
            'name': 'Summer Day (July)',
            'features': [65.0, 1015.0, 12.0, 30.0, 7.0, 20.0, 7, 200, 1, 2]  # Summer
        },
        {
            'name': 'Winter Day (January)', 
            'features': [80.0, 1020.0, 18.0, 85.0, 2.0, 10.0, 1, 15, 0, 0]   # Winter
        },
        {
            'name': 'Spring Day (April)',
            'features': [70.0, 1010.0, 15.0, 60.0, 5.0, 15.0, 4, 100, 0, 1]  # Spring
        }
    ]
    
    for scenario in test_scenarios:
        # Predict temperature
        temp_input = np.array(scenario['features']).reshape(1, -1)
        predicted_temp = rf_temp.predict(temp_input)[0]
        
        # Predict condition (include predicted temperature)
        cond_input = np.append(scenario['features'], predicted_temp).reshape(1, -1)
        predicted_condition = rf_cond.predict(cond_input)[0]
        
        print(f"\n{scenario['name']}:")
        print(f"  Input: Humidity={scenario['features'][0]}%, Pressure={scenario['features'][1]}hPa, Wind={scenario['features'][2]}km/h")
        print(f"  Predicted Temperature: {predicted_temp:.1f}°C")
        print(f"  Predicted Condition: {predicted_condition}")
    
    # Create a simple visualization
    print("\n=== Creating Visualizations ===")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Temperature over time (sample)
    sample_data = df.sample(500).sort_values('date')
    axes[0, 0].plot(sample_data['date'], sample_data['temperature'], alpha=0.7, linewidth=0.8)
    axes[0, 0].set_title('Temperature Trends (Sample)')
    axes[0, 0].set_ylabel('Temperature (°C)')
    
    # Temperature distribution
    axes[0, 1].hist(df['temperature'], bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[0, 1].set_title('Temperature Distribution')
    axes[0, 1].set_xlabel('Temperature (°C)')
    axes[0, 1].set_ylabel('Frequency')
    
    # Monthly temperature patterns
    monthly_temp = df.groupby('month')['temperature'].mean()
    axes[1, 0].plot(monthly_temp.index, monthly_temp.values, marker='o', linewidth=2, markersize=8)
    axes[1, 0].set_title('Average Monthly Temperature')
    axes[1, 0].set_xlabel('Month')
    axes[1, 0].set_ylabel('Temperature (°C)')
    axes[1, 0].set_xticks(range(1, 13))
    axes[1, 0].grid(True, alpha=0.3)
    
    # Weather conditions
    condition_counts = df['condition'].value_counts()
    axes[1, 1].bar(range(len(condition_counts)), condition_counts.values, color='skyblue', edgecolor='black')
    axes[1, 1].set_title('Weather Conditions Distribution')
    axes[1, 1].set_xlabel('Weather Condition')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_xticks(range(len(condition_counts)))
    axes[1, 1].set_xticklabels(condition_counts.index, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('weather_analysis_demo.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'weather_analysis_demo.png'")
    
    # Summary
    print(f"\n=== Summary ===")
    print(f"✓ Generated {len(df)} days of weather data for Kitchener")
    print(f"✓ Trained Random Forest models for temperature and weather conditions")
    print(f"✓ Temperature prediction RMSE: {rmse:.2f}°C (R² = {r2:.3f})")
    print(f"✓ Weather condition classification accuracy: {accuracy:.3f}")
    print(f"✓ Models can predict weather for different seasonal scenarios")
    print(f"✓ Visualization saved showing weather patterns and distributions")
    
    print(f"\n🌤️  Weather prediction system ready for Kitchener, Ontario!")
    
    return rf_temp, rf_cond, feature_cols

if __name__ == "__main__":
    demo_weather_prediction()
