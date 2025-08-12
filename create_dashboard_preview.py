#!/usr/bin/env python3
"""
Create Dashboard Preview Images
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# Set up the color scheme matching our dashboard
colors = {
    'primary_purple': '#6B46C1',
    'secondary_purple': '#8B5CF6', 
    'dark_purple': '#4C1D95',
    'accent_blue': '#3B82F6',
    'dark_blue': '#1E3A8A',
    'bg_dark': '#0F0F23',
    'bg_card': '#1A1B3E',
    'text_light': '#E5E7EB',
    'text_accent': '#A78BFA'
}

def create_dashboard_preview():
    """Create a preview image of the dashboard"""
    
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor(colors['bg_dark'])
    
    # Create main grid
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3, 
                         left=0.05, right=0.95, top=0.95, bottom=0.05)
    
    # Header
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.set_facecolor(colors['primary_purple'])
    ax_header.text(0.5, 0.5, '🌤️ Kitchener Weather ML Dashboard', 
                   ha='center', va='center', fontsize=24, color='white', weight='bold')
    ax_header.text(0.5, 0.1, 'Interactive Machine Learning Weather Prediction System', 
                   ha='center', va='center', fontsize=12, color=colors['text_light'])
    ax_header.set_xticks([])
    ax_header.set_yticks([])
    
    # Metric cards
    metrics = [
        ('10.1°C', 'Average Temperature'),
        ('28.5°C', 'Hottest Day (Jun 7)'),
        ('-7.7°C', 'Coldest Day (Dec 26)'),
        ('12', 'Perfect Days')
    ]
    
    for i, (value, label) in enumerate(metrics):
        ax = fig.add_subplot(gs[1, i])
        ax.set_facecolor(colors['bg_card'])
        
        # Add gradient effect
        gradient = np.linspace(0, 1, 100).reshape(1, -1)
        ax.imshow(gradient, extent=[0, 1, 0, 1], aspect='auto', 
                 cmap='viridis', alpha=0.3)
        
        ax.text(0.5, 0.7, value, ha='center', va='center', 
               fontsize=20, color=colors['secondary_purple'], weight='bold')
        ax.text(0.5, 0.3, label, ha='center', va='center', 
               fontsize=10, color=colors['text_accent'])
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Temperature trend chart
    ax_temp = fig.add_subplot(gs[2, :2])
    ax_temp.set_facecolor(colors['bg_card'])
    
    # Generate sample temperature data
    days = np.arange(365)
    temp_data = 10 + 15 * np.sin(2 * np.pi * (days - 80) / 365) + np.random.normal(0, 2, 365)
    
    ax_temp.plot(days, temp_data, color=colors['secondary_purple'], linewidth=2)
    ax_temp.fill_between(days, temp_data, alpha=0.3, color=colors['secondary_purple'])
    ax_temp.set_title('🌡️ Temperature Trend Throughout 2025', 
                     color=colors['text_light'], fontsize=14, pad=20)
    ax_temp.set_xlabel('Day of Year', color=colors['text_light'])
    ax_temp.set_ylabel('Temperature (°C)', color=colors['text_light'])
    ax_temp.tick_params(colors=colors['text_light'])
    ax_temp.grid(True, alpha=0.3, color=colors['secondary_purple'])
    
    # Weather conditions pie chart
    ax_pie = fig.add_subplot(gs[2, 2:])
    ax_pie.set_facecolor(colors['bg_card'])
    
    conditions = ['Partly Cloudy', 'Cloudy', 'Clear', 'Rain']
    percentages = [68.8, 17.0, 14.2, 0.1]
    pie_colors = [colors['secondary_purple'], colors['accent_blue'], 
                  colors['primary_purple'], colors['dark_blue']]
    
    wedges, texts, autotexts = ax_pie.pie(percentages, labels=conditions, 
                                         colors=pie_colors, autopct='%1.1f%%',
                                         startangle=90)
    
    for text in texts:
        text.set_color(colors['text_light'])
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_weight('bold')
    
    ax_pie.set_title('☁️ Weather Conditions Distribution - 2025', 
                    color=colors['text_light'], fontsize=14, pad=20)
    
    # Monthly temperature bars
    ax_monthly = fig.add_subplot(gs[3, :])
    ax_monthly.set_facecolor(colors['bg_card'])
    
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_temps = [-2.6, 1.8, 8.3, 16.1, 22.2, 24.4,
                     23.4, 18.6, 11.1, 3.9, -2.3, -4.6]
    
    bars = ax_monthly.bar(months, monthly_temps, 
                         color=[colors['accent_blue'] if temp < 0 else 
                               colors['secondary_purple'] if temp < 15 else
                               colors['primary_purple'] for temp in monthly_temps],
                         alpha=0.8)
    
    ax_monthly.set_title('📊 Monthly Temperature Statistics - 2025', 
                        color=colors['text_light'], fontsize=14, pad=20)
    ax_monthly.set_ylabel('Average Temperature (°C)', color=colors['text_light'])
    ax_monthly.tick_params(colors=colors['text_light'])
    ax_monthly.grid(True, alpha=0.3, color=colors['secondary_purple'], axis='y')
    
    # Add value labels on bars
    for bar, temp in zip(bars, monthly_temps):
        height = bar.get_height()
        ax_monthly.text(bar.get_x() + bar.get_width()/2., height + 0.5 if height > 0 else height - 1.5,
                       f'{temp:.1f}°C', ha='center', va='bottom' if height > 0 else 'top',
                       color=colors['text_light'], fontsize=8)
    
    # Add footer
    fig.text(0.5, 0.02, '🤖 Powered by Machine Learning | 🌤️ Weather Prediction System | 📊 Interactive Dashboard',
             ha='center', va='bottom', color=colors['text_accent'], fontsize=10)
    
    plt.savefig('dashboard_preview.png', dpi=300, bbox_inches='tight', 
                facecolor=colors['bg_dark'], edgecolor='none')
    print("✅ Dashboard preview saved as 'dashboard_preview.png'")
    
    return fig

def create_features_showcase():
    """Create a features showcase image"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor(colors['bg_dark'])
    
    features = [
        {
            'title': '📊 Overview Dashboard',
            'description': '• Real-time weather metrics\n• Interactive charts & graphs\n• Key statistics at a glance\n• Beautiful data visualizations',
            'icon': '📊'
        },
        {
            'title': '📅 Daily Predictions', 
            'description': '• Detailed daily forecasts\n• Temperature & conditions\n• Wind, humidity, visibility\n• Animated weather icons',
            'icon': '📅'
        },
        {
            'title': '📈 Monthly Analysis',
            'description': '• Month-by-month breakdown\n• Temperature trends\n• Condition statistics\n• Historical comparisons',
            'icon': '📈'
        },
        {
            'title': '🌡️ Smart Features',
            'description': '• ML-powered predictions\n• Interactive date selection\n• Dark purple/blue theme\n• Modern responsive design',
            'icon': '🌡️'
        }
    ]
    
    axes = [ax1, ax2, ax3, ax4]
    
    for ax, feature in zip(axes, features):
        ax.set_facecolor(colors['bg_card'])
        
        # Add gradient background
        gradient = np.linspace(0, 1, 100).reshape(-1, 1)
        ax.imshow(gradient, extent=[0, 1, 0, 1], aspect='auto', 
                 cmap='viridis', alpha=0.2)
        
        # Feature icon
        ax.text(0.5, 0.8, feature['icon'], ha='center', va='center',
               fontsize=40)
        
        # Feature title
        ax.text(0.5, 0.65, feature['title'], ha='center', va='center',
               fontsize=14, color=colors['text_light'], weight='bold')
        
        # Feature description
        ax.text(0.5, 0.35, feature['description'], ha='center', va='center',
               fontsize=10, color=colors['text_accent'], 
               linespacing=1.5, multialignment='left')
        
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Add border
        for spine in ax.spines.values():
            spine.set_edgecolor(colors['secondary_purple'])
            spine.set_linewidth(2)
    
    fig.suptitle('🌤️ Dashboard Features Overview', 
                fontsize=20, color=colors['text_light'], weight='bold', y=0.95)
    
    plt.tight_layout()
    plt.savefig('dashboard_features.png', dpi=300, bbox_inches='tight',
                facecolor=colors['bg_dark'], edgecolor='none')
    print("✅ Dashboard features showcase saved as 'dashboard_features.png'")
    
    return fig

if __name__ == "__main__":
    print("🎨 Creating dashboard preview images...")
    create_dashboard_preview()
    create_features_showcase()
    print("🎉 Preview images created successfully!")
