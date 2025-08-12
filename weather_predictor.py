import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
import warnings
warnings.filterwarnings('ignore')

class KitchenerWeatherPredictor:
    def __init__(self, data_file='kitchener_weather_data.csv'):
        """
        Initialize the weather predictor with data
        """
        self.data_file = data_file
        self.df = None
        self.temperature_model = None
        self.condition_model = None
        self.precipitation_model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_and_explore_data(self):
        """
        Load and explore the weather data
        """
        print("Loading weather data...")
        self.df = pd.read_csv(self.data_file)
        self.df['date'] = pd.to_datetime(self.df['date'])
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")
        
        # Basic statistics
        print("\nBasic Statistics:")
        print(self.df.describe())
        
        # Missing values
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        return self.df
    
    def visualize_data(self):
        """
        Create visualizations for the weather data
        """
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Temperature over time
        axes[0, 0].plot(self.df['date'], self.df['temperature'], alpha=0.7, linewidth=0.5)
        axes[0, 0].set_title('Temperature Over Time')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Temperature distribution
        axes[0, 1].hist(self.df['temperature'], bins=50, alpha=0.7, color='orange')
        axes[0, 1].set_title('Temperature Distribution')
        axes[0, 1].set_xlabel('Temperature (°C)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Weather conditions
        condition_counts = self.df['condition'].value_counts()
        axes[0, 2].pie(condition_counts.values, labels=condition_counts.index, autopct='%1.1f%%')
        axes[0, 2].set_title('Weather Conditions Distribution')
        
        # Seasonal temperature patterns
        monthly_temp = self.df.groupby('month')['temperature'].mean()
        axes[1, 0].plot(monthly_temp.index, monthly_temp.values, marker='o', linewidth=2)
        axes[1, 0].set_title('Average Monthly Temperature')
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel('Temperature (°C)')
        axes[1, 0].set_xticks(range(1, 13))
        
        # Correlation heatmap
        numeric_cols = ['temperature', 'humidity', 'pressure', 'wind_speed', 'cloud_cover', 'uv_index', 'visibility']
        correlation_matrix = self.df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1])
        axes[1, 1].set_title('Feature Correlation Matrix')
        
        # Precipitation vs Temperature
        axes[1, 2].scatter(self.df['temperature'], self.df['precipitation'], alpha=0.5)
        axes[1, 2].set_title('Precipitation vs Temperature')
        axes[1, 2].set_xlabel('Temperature (°C)')
        axes[1, 2].set_ylabel('Precipitation (mm)')
        
        plt.tight_layout()
        plt.savefig('weather_data_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def prepare_features(self):
        """
        Prepare features for machine learning models
        """
        # Create additional features
        self.df['temp_squared'] = self.df['temperature'] ** 2
        self.df['humidity_pressure_interaction'] = self.df['humidity'] * self.df['pressure'] / 10000
        self.df['season'] = self.df['month'].apply(self._get_season)
        
        # Encode categorical variables
        self.df['condition_encoded'] = self.label_encoder.fit_transform(self.df['condition'])
        
        # Feature columns for different models
        self.feature_cols = ['humidity', 'pressure', 'wind_speed', 'cloud_cover', 
                           'uv_index', 'visibility', 'month', 'day_of_year', 
                           'is_weekend', 'season']
        
        return self.df
    
    def _get_season(self, month):
        """
        Convert month to season
        """
        if month in [12, 1, 2]:
            return 0  # Winter
        elif month in [3, 4, 5]:
            return 1  # Spring
        elif month in [6, 7, 8]:
            return 2  # Summer
        else:
            return 3  # Fall
    
    def train_temperature_model(self):
        """
        Train models to predict temperature
        """
        print("\nTraining temperature prediction models...")
        
        X = self.df[self.feature_cols]
        y = self.df['temperature']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Try different models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression(),
            'SVR': SVR(kernel='rbf', C=100, gamma=0.1)
        }
        
        best_score = 0
        best_model = None
        results = {}
        
        for name, model in models.items():
            if name == 'Random Forest':
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {'MSE': mse, 'R2': r2, 'RMSE': np.sqrt(mse)}
            
            if r2 > best_score:
                best_score = r2
                best_model = model
                self.temperature_model = model
        
        print("\nTemperature Model Results:")
        for name, metrics in results.items():
            print(f"{name}: RMSE = {metrics['RMSE']:.2f}°C, R² = {metrics['R2']:.4f}")
        
        # Feature importance (for Random Forest)
        if hasattr(self.temperature_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_cols,
                'importance': self.temperature_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 5 Most Important Features for Temperature Prediction:")
            print(feature_importance.head())
        
        return results
    
    def train_condition_model(self):
        """
        Train models to predict weather conditions
        """
        print("\nTraining weather condition prediction models...")
        
        X = self.df[self.feature_cols + ['temperature']]  # Include temperature as feature
        y = self.df['condition']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Try different models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'SVC': SVC(kernel='rbf', random_state=42)
        }
        
        best_score = 0
        best_model = None
        
        for name, model in models.items():
            if name == 'Random Forest':
                model.fit(X_train, y_train)
                score = model.score(X_test, y_test)
            else:
                model.fit(X_train_scaled, y_train)
                score = model.score(X_test_scaled, y_test)
            
            print(f"{name} Accuracy: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_model = model
                self.condition_model = model
        
        # Detailed evaluation for the best model
        if hasattr(self.condition_model, 'predict'):
            if isinstance(self.condition_model, RandomForestClassifier):
                y_pred = self.condition_model.predict(X_test)
            else:
                y_pred = self.condition_model.predict(X_test_scaled)
            
            print(f"\nBest Model Classification Report:")
            print(classification_report(y_test, y_pred))
        
        return best_score
    
    def predict_weather(self, input_features):
        """
        Predict weather for given input features
        """
        if self.temperature_model is None or self.condition_model is None:
            raise ValueError("Models not trained yet. Please train models first.")
        
        # Prepare input
        input_df = pd.DataFrame([input_features])
        
        # Predict temperature
        if isinstance(self.temperature_model, RandomForestRegressor):
            temp_pred = self.temperature_model.predict(input_df[self.feature_cols])[0]
        else:
            temp_pred = self.temperature_model.predict(
                self.scaler.transform(input_df[self.feature_cols]))[0]
        
        # Predict condition (include predicted temperature)
        input_df['temperature'] = temp_pred
        if isinstance(self.condition_model, RandomForestClassifier):
            condition_pred = self.condition_model.predict(input_df[self.feature_cols + ['temperature']])[0]
        else:
            condition_pred = self.condition_model.predict(
                self.scaler.transform(input_df[self.feature_cols + ['temperature']]))[0]
        
        return {
            'predicted_temperature': round(temp_pred, 1),
            'predicted_condition': condition_pred
        }
    
    def run_complete_analysis(self):
        """
        Run the complete weather analysis pipeline
        """
        print("=== Kitchener Weather Prediction Analysis ===\n")
        
        # Load and explore data
        self.load_and_explore_data()
        
        # Visualize data
        self.visualize_data()
        
        # Prepare features
        self.prepare_features()
        
        # Train models
        temp_results = self.train_temperature_model()
        condition_results = self.train_condition_model()
        
        # Example prediction
        print("\n=== Example Prediction ===")
        example_input = {
            'humidity': 65.0,
            'pressure': 1015.0,
            'wind_speed': 12.0,
            'cloud_cover': 40.0,
            'uv_index': 5.0,
            'visibility': 15.0,
            'month': 7,  # July
            'day_of_year': 200,
            'is_weekend': 0,
            'season': 2  # Summer
        }
        
        prediction = self.predict_weather(example_input)
        print(f"Input conditions: {example_input}")
        print(f"Predicted Temperature: {prediction['predicted_temperature']}°C")
        print(f"Predicted Condition: {prediction['predicted_condition']}")
        
        return temp_results, condition_results

def main():
    """
    Main function to run the weather prediction analysis
    """
    # Initialize the predictor
    predictor = KitchenerWeatherPredictor()
    
    # Run complete analysis
    predictor.run_complete_analysis()

if __name__ == "__main__":
    main()
