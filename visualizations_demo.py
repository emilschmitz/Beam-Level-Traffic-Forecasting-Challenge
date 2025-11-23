"""
Traffic Forecasting Visualization Demo
Generates sample visualizations to demonstrate the visualization capabilities
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10


def generate_sample_data():
    """Generate realistic sample traffic data for demonstration"""
    np.random.seed(42)

    # Parameters
    n_hours = 840  # 5 weeks * 168 hours/week
    n_stations = 30
    n_cells_per_station = 3
    n_beams_per_cell = 32
    n_beams = n_stations * n_cells_per_station * n_beams_per_cell  # 2880

    # Generate time-based patterns
    hours = np.arange(n_hours)
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7

    # Create base patterns
    # Daily pattern (peak during business hours)
    daily_pattern = 0.5 + 0.5 * np.sin((hour_of_day - 6) * np.pi / 12)
    # Weekly pattern (lower on weekends)
    weekly_pattern = np.where(day_of_week < 5, 1.0, 0.7)

    # Generate traffic data for each beam
    beam_data = {}
    for station in range(n_stations):
        for cell in range(n_cells_per_station):
            for beam in range(n_beams_per_cell):
                col_name = f"{station}_{cell}_{beam}"

                # Base activity level (some beams are more active than others)
                base_activity = np.random.exponential(0.3)

                # Add trends
                trend = np.random.normal(0, 0.0001, n_hours).cumsum()

                # Combine patterns with noise
                traffic = (base_activity * daily_pattern * weekly_pattern +
                          trend +
                          np.random.normal(0, 0.1, n_hours))

                # Add some zeros (30% of values)
                zero_mask = np.random.random(n_hours) < 0.3
                traffic[zero_mask] = 0

                # Ensure non-negative
                traffic = np.maximum(traffic, 0)

                beam_data[col_name] = traffic

    df = pd.DataFrame(beam_data)

    # Generate other metrics with correlations
    traffic_mr = df * np.random.uniform(0.5, 1.5) + np.random.normal(0, 0.05, df.shape)
    traffic_time = df * np.random.uniform(0.3, 0.8) + np.random.normal(0, 0.03, df.shape)
    traffic_prb = df * np.random.uniform(0.6, 1.2) + np.random.normal(0, 0.04, df.shape)

    return df.clip(lower=0), traffic_mr.clip(lower=0), traffic_time.clip(lower=0), traffic_prb.clip(lower=0)


def create_overview_dashboard(traffic_vol):
    """Create a comprehensive overview dashboard"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Time series of average traffic
    ax1 = fig.add_subplot(gs[0, :])
    avg_traffic = traffic_vol.mean(axis=1)
    ax1.plot(avg_traffic.values, linewidth=2, color='#2E86AB', alpha=0.8)
    ax1.fill_between(range(len(avg_traffic)), avg_traffic.values, alpha=0.3, color='#2E86AB')
    ax1.set_title('Average Traffic Volume Over Time (All Beams)', fontsize=16, fontweight='bold', pad=15)
    ax1.set_xlabel('Time (hours)', fontsize=12)
    ax1.set_ylabel('Traffic Volume', fontsize=12)
    ax1.grid(alpha=0.3, linestyle='--')

    # Add week markers
    for week in range(1, 6):
        ax1.axvline(x=week*168, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
        if week < 5:
            ax1.text(week*168 + 10, ax1.get_ylim()[1] * 0.95, f'Week {week+1}',
                    fontsize=9, color='red', alpha=0.7)

    # 2. Heatmap of sample beams
    ax2 = fig.add_subplot(gs[1, :2])
    sample_beams = np.random.choice(traffic_vol.columns, 50, replace=False)
    sample_data = traffic_vol[sample_beams].T
    im = ax2.imshow(sample_data.values, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax2.set_title('Traffic Heatmap (50 Random Beams)', fontsize=14, fontweight='bold', pad=10)
    ax2.set_xlabel('Time (hours)', fontsize=11)
    ax2.set_ylabel('Beam ID', fontsize=11)
    plt.colorbar(im, ax=ax2, label='Traffic Volume')

    # 3. Distribution of mean traffic
    ax3 = fig.add_subplot(gs[1, 2])
    beam_means = traffic_vol.mean()
    ax3.hist(beam_means, bins=40, color='#06A77D', alpha=0.7, edgecolor='black')
    ax3.axvline(beam_means.median(), color='red', linestyle='--', linewidth=2,
               label=f'Median: {beam_means.median():.3f}')
    ax3.set_title('Distribution of\nMean Traffic', fontsize=13, fontweight='bold')
    ax3.set_xlabel('Mean Traffic', fontsize=10)
    ax3.set_ylabel('Count', fontsize=10)
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3, axis='y')

    # 4. Daily pattern
    ax4 = fig.add_subplot(gs[2, 0])
    hourly_data = pd.DataFrame({
        'traffic': avg_traffic.values,
        'hour': [i % 24 for i in range(len(avg_traffic))]
    })
    hourly_pattern = hourly_data.groupby('hour')['traffic'].mean()
    ax4.plot(hourly_pattern.index, hourly_pattern.values, marker='o', linewidth=2.5,
            markersize=7, color='#F18F01', alpha=0.8)
    ax4.fill_between(hourly_pattern.index, hourly_pattern.values, alpha=0.3, color='#F18F01')
    ax4.set_title('Average Daily Pattern', fontsize=13, fontweight='bold')
    ax4.set_xlabel('Hour of Day', fontsize=10)
    ax4.set_ylabel('Avg Traffic', fontsize=10)
    ax4.set_xticks(range(0, 24, 3))
    ax4.grid(alpha=0.3)

    # 5. Weekly trend
    ax5 = fig.add_subplot(gs[2, 1])
    weekly_avgs = []
    for week in range(5):
        start = week * 168
        end = (week + 1) * 168
        weekly_avgs.append(avg_traffic.iloc[start:end].mean())

    bars = ax5.bar(range(1, 6), weekly_avgs, color=['#A23B72', '#F18F01', '#06A77D', '#2E86AB', '#C73E1D'],
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax5.set_title('Average Traffic by Week', fontsize=13, fontweight='bold')
    ax5.set_xlabel('Week', fontsize=10)
    ax5.set_ylabel('Avg Traffic', fontsize=10)
    ax5.set_xticks(range(1, 6))
    ax5.grid(alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, weekly_avgs)):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 6. Top beams
    ax6 = fig.add_subplot(gs[2, 2])
    top_beams = beam_means.nlargest(15)
    y_pos = range(len(top_beams))
    ax6.barh(y_pos, top_beams.values, color='#C73E1D', alpha=0.7, edgecolor='black')
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels([name.replace('_', '\n') for name in top_beams.index], fontsize=7)
    ax6.set_title('Top 15 Most Active Beams', fontsize=13, fontweight='bold')
    ax6.set_xlabel('Mean Traffic', fontsize=10)
    ax6.invert_yaxis()
    ax6.grid(alpha=0.3, axis='x')

    # Add main title
    fig.suptitle('Beam-Level Traffic Forecasting - Overview Dashboard',
                fontsize=20, fontweight='bold', y=0.995)

    return fig


def create_forecast_comparison(traffic_vol):
    """Create a visualization comparing actual vs forecast (simulated)"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Select a few interesting beams
    beam_means = traffic_vol.mean()
    high_traffic_beam = beam_means.idxmax()
    median_traffic_beam = beam_means.median()
    median_beam = beam_means.iloc[(beam_means - median_traffic_beam).abs().argsort()[:1]].index[0]

    # Simulate train/test split (first 5 weeks train, simulate week 6 prediction)
    train_hours = 840
    forecast_hours = 168

    # Generate simulated forecasts (simple seasonality-based)
    def simulate_forecast(beam_col):
        historical = beam_col.values
        # Use last week as forecast with some noise
        last_week = historical[-168:]
        forecast = last_week * np.random.uniform(0.95, 1.05, 168) + np.random.normal(0, 0.02, 168)
        return np.maximum(forecast, 0)

    beams_to_plot = [
        (high_traffic_beam, "High Traffic Beam"),
        (median_beam, "Median Traffic Beam"),
        (np.random.choice(traffic_vol.columns), "Random Beam 1"),
        (np.random.choice(traffic_vol.columns), "Random Beam 2")
    ]

    for idx, (beam, label) in enumerate(beams_to_plot):
        ax = axes[idx // 2, idx % 2]

        actual = traffic_vol[beam].values
        forecast = simulate_forecast(traffic_vol[beam])

        # Plot last 3 weeks of history
        history_window = 504  # 3 weeks
        ax.plot(range(history_window), actual[-history_window:],
               label='Historical', linewidth=2, color='#2E86AB', alpha=0.8)

        # Plot forecast
        forecast_x = range(history_window, history_window + forecast_hours)
        ax.plot(forecast_x, forecast,
               label='Forecast', linewidth=2, color='#F18F01', linestyle='--', alpha=0.8)

        # Add confidence interval
        upper_bound = forecast * 1.15
        lower_bound = forecast * 0.85
        ax.fill_between(forecast_x, lower_bound, upper_bound,
                        alpha=0.2, color='#F18F01', label='Confidence Interval')

        ax.axvline(x=history_window, color='red', linestyle=':', linewidth=2, alpha=0.5)
        ax.text(history_window + 5, ax.get_ylim()[1] * 0.9, 'Forecast Start',
               fontsize=9, color='red', alpha=0.7)

        ax.set_title(f'{label}\n({beam})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (hours)', fontsize=10)
        ax.set_ylabel('Traffic Volume', fontsize=10)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(alpha=0.3, linestyle='--')

    fig.suptitle('Traffic Forecasting: Historical vs Predicted (Demo)',
                fontsize=18, fontweight='bold')
    plt.tight_layout()

    return fig


def main():
    """Generate demo visualizations"""
    print("🎨 Traffic Forecasting Visualization Demo")
    print("=" * 70)
    print("Generating sample data and visualizations...")
    print()

    # Create output directory
    output_dir = Path('visualizations')
    output_dir.mkdir(exist_ok=True)

    # Generate sample data
    print("📊 Generating realistic sample traffic data...")
    print("   • 2,880 beams (30 stations × 3 cells × 32 beams)")
    print("   • 840 hours (5 weeks of hourly data)")
    traffic_vol, traffic_mr, traffic_time, traffic_prb = generate_sample_data()
    print("   ✓ Sample data generated")
    print()

    # Create visualizations
    print("🎨 Creating visualizations...")

    print("   1. Overview Dashboard...")
    fig1 = create_overview_dashboard(traffic_vol)
    fig1.savefig(output_dir / 'overview_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print("      ✓ Saved: overview_dashboard.png")

    print("   2. Forecast Comparison...")
    fig2 = create_forecast_comparison(traffic_vol)
    fig2.savefig(output_dir / 'forecast_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print("      ✓ Saved: forecast_comparison.png")

    print()
    print("=" * 70)
    print(f"✨ Visualizations saved to: {output_dir.absolute()}/")
    print()
    print("📁 Generated files:")
    print("   • overview_dashboard.png - Comprehensive traffic analysis dashboard")
    print("   • forecast_comparison.png - Forecasting performance visualization")
    print()
    print("💡 Note: These are generated with sample data for demonstration.")
    print("   To use real data, place CSV files in 'input-data/' directory and run")
    print("   'python visualizations.py' instead.")
    print("=" * 70)


if __name__ == "__main__":
    main()
