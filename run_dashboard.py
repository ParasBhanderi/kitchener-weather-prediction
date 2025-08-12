#!/usr/bin/env python3
"""
Dashboard Launcher for Kitchener Weather ML Project
"""

import subprocess
import sys
import os
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = ['streamlit', 'plotly', 'pandas', 'numpy']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print(f"📦 Installing missing packages...")
        
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing_packages)
            print("✅ Packages installed successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to install packages. Please install manually:")
            print(f"pip install {' '.join(missing_packages)}")
            return False
    
    return True

def check_data_files():
    """Check if required data files exist"""
    required_files = [
        'kitchener_2025_predictions.csv',
        'kitchener_weather_extended.csv'
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing data files: {', '.join(missing_files)}")
        print("📊 Generating missing data files...")
        
        try:
            # Run the prediction generator
            subprocess.check_call([sys.executable, 'predict_2025.py'])
            print("✅ Data files generated successfully!")
        except subprocess.CalledProcessError:
            print("❌ Failed to generate data files.")
            print("💡 Please run 'python3 predict_2025.py' manually first.")
            return False
    
    return True

def launch_dashboard():
    """Launch the Streamlit dashboard"""
    print("🚀 Launching Kitchener Weather ML Dashboard...")
    print("🌐 Dashboard will open in your web browser")
    print("🛑 Press Ctrl+C to stop the dashboard")
    print("="*50)
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 'dashboard.py',
            '--theme.base', 'dark',
            '--theme.primaryColor', '#8B5CF6',
            '--theme.backgroundColor', '#0F0F23',
            '--theme.secondaryBackgroundColor', '#1A1B3E'
        ])
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped. Thanks for using the Weather ML Dashboard!")
    except Exception as e:
        print(f"❌ Error launching dashboard: {e}")
        print("💡 Try running: streamlit run dashboard.py")

def main():
    """Main launcher function"""
    print("🌤️  Kitchener Weather ML Dashboard Launcher")
    print("="*50)
    
    # Check if we're in the right directory
    if not Path('dashboard.py').exists():
        print("❌ dashboard.py not found in current directory")
        print("💡 Please run this script from the project directory")
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check data files
    if not check_data_files():
        sys.exit(1)
    
    # Launch dashboard
    launch_dashboard()

if __name__ == "__main__":
    main()
