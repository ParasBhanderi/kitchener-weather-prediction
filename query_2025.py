#!/usr/bin/env python3
"""
Query Specific Dates in 2025 Weather Predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime
import sys

class Weather2025Query:
    def __init__(self):
        self.predictions = None
        self.load_predictions()
    
    def load_predictions(self):
        """Load the 2025 predictions"""
        try:
            self.predictions = pd.read_csv('kitchener_2025_predictions.csv')
            self.predictions['date'] = pd.to_datetime(self.predictions['date'])
            print("✅ 2025 weather predictions loaded successfully!")
        except FileNotFoundError:
            print("❌ 2025 predictions not found. Please run 'python3 predict_2025.py' first.")
            sys.exit(1)
    
    def query_date(self, date_str):
        """Query weather for a specific date"""
        try:
            query_date = pd.to_datetime(date_str)
            if query_date.year != 2025:
                return None, "Date must be in 2025"
            
            result = self.predictions[self.predictions['date'] == query_date]
            if len(result) == 0:
                return None, "Date not found"
            
            return result.iloc[0], None
        except:
            return None, "Invalid date format. Use YYYY-MM-DD"
    
    def query_month(self, month):
        """Query weather for an entire month"""
        month_data = self.predictions[self.predictions['month'] == month]
        if len(month_data) == 0:
            return None
        return month_data
    
    def query_season(self, season):
        """Query weather for a season (0=Winter, 1=Spring, 2=Summer, 3=Fall)"""
        season_data = self.predictions[self.predictions['season'] == season]
        return season_data
    
    def query_date_range(self, start_date, end_date):
        """Query weather for a date range"""
        try:
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            
            mask = (self.predictions['date'] >= start) & (self.predictions['date'] <= end)
            return self.predictions[mask]
        except:
            return None
    
    def format_weather_output(self, weather_data):
        """Format weather data for display"""
        if weather_data is None:
            return "No data found"
        
        temp = weather_data['predicted_temperature']
        condition = weather_data['predicted_condition']
        date = weather_data['date'].strftime('%A, %B %d, 2025')
        
        # Temperature description
        if temp < -10:
            temp_desc = "Very Cold ❄️"
        elif temp < 0:
            temp_desc = "Cold 🧊"
        elif temp < 10:
            temp_desc = "Cool 🧥"
        elif temp < 20:
            temp_desc = "Mild 👕"
        elif temp < 25:
            temp_desc = "Warm ☀️"
        else:
            temp_desc = "Hot 🔥"
        
        # Condition emoji
        condition_emoji = {
            'Clear': '☀️',
            'Partly Cloudy': '⛅',
            'Cloudy': '☁️',
            'Rain': '🌧️',
            'Snow': '❄️',
            'Sleet': '🌨️'
        }.get(condition, '🌤️')
        
        return f"""
📅 {date}
🌡️  Temperature: {temp:.1f}°C ({temp_desc})
{condition_emoji}  Condition: {condition}
💨 Wind: {weather_data['wind_speed']:.1f} km/h
💧 Humidity: {weather_data['humidity']:.1f}%
👁️  Visibility: {weather_data['visibility']:.1f} km
"""
    
    def run_interactive(self):
        """Run interactive query system"""
        print("🌤️ Kitchener 2025 Weather Query System 🌤️")
        print("Query weather predictions for any date in 2025")
        
        while True:
            print("\n" + "="*50)
            print("Choose an option:")
            print("1. Query specific date")
            print("2. Query entire month")
            print("3. Query date range")
            print("4. Query by season")
            print("5. Show special days")
            print("6. Monthly summary")
            print("7. Exit")
            
            choice = input("\nEnter your choice (1-7): ").strip()
            
            if choice == '1':
                self.handle_date_query()
            elif choice == '2':
                self.handle_month_query()
            elif choice == '3':
                self.handle_range_query()
            elif choice == '4':
                self.handle_season_query()
            elif choice == '5':
                self.show_special_days()
            elif choice == '6':
                self.show_monthly_summary()
            elif choice == '7':
                print("Thanks for using the Weather Query System! 🌈")
                break
            else:
                print("Invalid choice. Please enter 1-7.")
    
    def handle_date_query(self):
        """Handle single date query"""
        date_input = input("Enter date (YYYY-MM-DD, e.g., 2025-07-15): ").strip()
        weather_data, error = self.query_date(date_input)
        
        if error:
            print(f"❌ {error}")
        else:
            print(self.format_weather_output(weather_data))
    
    def handle_month_query(self):
        """Handle month query"""
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December']
        
        print("Available months:")
        for i, month in enumerate(month_names, 1):
            print(f"{i:2d}. {month}")
        
        try:
            month = int(input("Enter month number (1-12): ").strip())
            if 1 <= month <= 12:
                month_data = self.query_month(month)
                if month_data is not None:
                    avg_temp = month_data['predicted_temperature'].mean()
                    min_temp = month_data['predicted_temperature'].min()
                    max_temp = month_data['predicted_temperature'].max()
                    common_condition = month_data['predicted_condition'].mode()[0]
                    
                    print(f"\n📊 {month_names[month-1]} 2025 Summary:")
                    print(f"🌡️  Average Temperature: {avg_temp:.1f}°C")
                    print(f"🔥 Highest Temperature: {max_temp:.1f}°C")
                    print(f"❄️  Lowest Temperature: {min_temp:.1f}°C")
                    print(f"☁️  Most Common Condition: {common_condition}")
                    print(f"📅 Total Days: {len(month_data)}")
                    
                    # Show condition distribution
                    print(f"\\nCondition Breakdown:")
                    conditions = month_data['predicted_condition'].value_counts()
                    for condition, count in conditions.items():
                        percentage = (count / len(month_data)) * 100
                        print(f"   {condition}: {count} days ({percentage:.1f}%)")
                else:
                    print("No data found for that month.")
            else:
                print("Invalid month. Please enter 1-12.")
        except ValueError:
            print("Invalid input. Please enter a number.")
    
    def handle_range_query(self):
        """Handle date range query"""
        start_date = input("Enter start date (YYYY-MM-DD): ").strip()
        end_date = input("Enter end date (YYYY-MM-DD): ").strip()
        
        range_data = self.query_date_range(start_date, end_date)
        if range_data is not None and len(range_data) > 0:
            avg_temp = range_data['predicted_temperature'].mean()
            min_temp = range_data['predicted_temperature'].min()
            max_temp = range_data['predicted_temperature'].max()
            
            print(f"\n📊 Weather Summary from {start_date} to {end_date}:")
            print(f"🌡️  Average Temperature: {avg_temp:.1f}°C")
            print(f"🔥 Highest Temperature: {max_temp:.1f}°C")
            print(f"❄️  Lowest Temperature: {min_temp:.1f}°C")
            print(f"📅 Total Days: {len(range_data)}")
            
            # Show top conditions
            conditions = range_data['predicted_condition'].value_counts()
            print(f"\\nTop Weather Conditions:")
            for condition, count in conditions.head(3).items():
                percentage = (count / len(range_data)) * 100
                print(f"   {condition}: {count} days ({percentage:.1f}%)")
        else:
            print("No data found for that date range.")
    
    def handle_season_query(self):
        """Handle season query"""
        seasons = ['Winter (Dec-Feb)', 'Spring (Mar-May)', 'Summer (Jun-Aug)', 'Fall (Sep-Nov)']
        
        print("Available seasons:")
        for i, season in enumerate(seasons):
            print(f"{i}. {season}")
        
        try:
            season = int(input("Enter season number (0-3): ").strip())
            if 0 <= season <= 3:
                season_data = self.query_season(season)
                if len(season_data) > 0:
                    avg_temp = season_data['predicted_temperature'].mean()
                    min_temp = season_data['predicted_temperature'].min()
                    max_temp = season_data['predicted_temperature'].max()
                    
                    print(f"\n📊 {seasons[season]} 2025 Summary:")
                    print(f"🌡️  Average Temperature: {avg_temp:.1f}°C")
                    print(f"🔥 Highest Temperature: {max_temp:.1f}°C")
                    print(f"❄️  Lowest Temperature: {min_temp:.1f}°C")
                    print(f"📅 Total Days: {len(season_data)}")
                    
                    # Show condition distribution
                    conditions = season_data['predicted_condition'].value_counts()
                    print(f"\\nCondition Distribution:")
                    for condition, count in conditions.items():
                        percentage = (count / len(season_data)) * 100
                        print(f"   {condition}: {count} days ({percentage:.1f}%)")
                else:
                    print("No data found for that season.")
            else:
                print("Invalid season. Please enter 0-3.")
        except ValueError:
            print("Invalid input. Please enter a number.")
    
    def show_special_days(self):
        """Show special weather days"""
        # Hottest and coldest days
        hottest = self.predictions.loc[self.predictions['predicted_temperature'].idxmax()]
        coldest = self.predictions.loc[self.predictions['predicted_temperature'].idxmin()]
        
        print("🌟 Special Weather Days in 2025:")
        print(f"\\n🔥 HOTTEST DAY:")
        print(self.format_weather_output(hottest))
        
        print(f"❄️ COLDEST DAY:")
        print(self.format_weather_output(coldest))
        
        # Perfect days
        perfect_days = self.predictions[
            (self.predictions['predicted_temperature'].between(18, 25)) & 
            (self.predictions['predicted_condition'] == 'Clear')
        ]
        
        print(f"☀️ PERFECT DAYS (18-25°C + Clear): {len(perfect_days)} total")
        if len(perfect_days) > 0:
            print("   First 5 perfect days:")
            for _, day in perfect_days.head(5).iterrows():
                date_str = day['date'].strftime('%Y-%m-%d')
                print(f"   📅 {date_str}: {day['predicted_temperature']:.1f}°C")
    
    def show_monthly_summary(self):
        """Show complete monthly summary"""
        print("📊 Complete 2025 Monthly Summary for Kitchener:")
        print("="*70)
        print(f"{'Month':<12} {'Avg°C':<8} {'Min°C':<8} {'Max°C':<8} {'Top Condition':<15}")
        print("-"*70)
        
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December']
        
        for month in range(1, 13):
            month_data = self.predictions[self.predictions['month'] == month]
            avg_temp = month_data['predicted_temperature'].mean()
            min_temp = month_data['predicted_temperature'].min()
            max_temp = month_data['predicted_temperature'].max()
            top_condition = month_data['predicted_condition'].mode()[0]
            
            print(f"{month_names[month-1]:<12} {avg_temp:<8.1f} {min_temp:<8.1f} {max_temp:<8.1f} {top_condition:<15}")

def main():
    """Main function"""
    query_system = Weather2025Query()
    
    if len(sys.argv) > 1:
        # Command line mode
        date_arg = sys.argv[1]
        weather_data, error = query_system.query_date(date_arg)
        if error:
            print(f"❌ {error}")
        else:
            print(query_system.format_weather_output(weather_data))
    else:
        # Interactive mode
        query_system.run_interactive()

if __name__ == "__main__":
    main()
