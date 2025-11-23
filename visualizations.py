"""
Traffic Forecasting Visualization Suite
Creates comprehensive visualizations for beam-level traffic forecasting analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10


def load_data():
    """Load the traffic data"""
    data_dir = Path('input-data')

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory {data_dir} not found")

    traffic_dlthpvol = pd.read_csv(data_dir / "traffic_DLThpVol.csv", index_col=0)
    traffic_mr = pd.read_csv(data_dir / "traffic_MR_number.csv", index_col=0)
    traffic_dlthptime = pd.read_csv(data_dir / "traffic_DLThpTime.csv", index_col=0)
    traffic_dlprb = pd.read_csv(data_dir / "traffic_DLPRB.csv", index_col=0)

    return traffic_dlthpvol, traffic_mr, traffic_dlthptime, traffic_dlprb


def extract_station_cell_beam(column_name):
    """Extract station, cell, and beam IDs from column name"""
    parts = column_name.split('_')
    return int(parts[0]), int(parts[1]), int(parts[2])


def create_temporal_heatmap(df, title="Traffic Volume Heatmap", sample_beams=100):
    """Create a heatmap showing traffic patterns over time"""
    # Sample random beams to make visualization manageable
    np.random.seed(42)
    sampled_cols = np.random.choice(df.columns, size=min(sample_beams, len(df.columns)), replace=False)
    df_sampled = df[sampled_cols]

    fig, ax = plt.subplots(figsize=(16, 8))

    # Create heatmap
    sns.heatmap(df_sampled.T, cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Traffic Volume'})

    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('Beam ID (sampled)', fontsize=12)

    # Customize x-axis to show weeks
    week_positions = [0, 168, 336, 504, 672, 840]
    week_labels = ['Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5', 'End']
    ax.set_xticks(week_positions)
    ax.set_xticklabels(week_labels)

    plt.tight_layout()
    return fig


def create_station_comparison(df):
    """Compare average traffic across different base stations"""
    # Calculate mean traffic for each beam
    beam_means = df.mean()

    # Extract station IDs and group
    station_data = {}
    for col in df.columns:
        station, cell, beam = extract_station_cell_beam(col)
        if station not in station_data:
            station_data[station] = []
        station_data[station].append(beam_means[col])

    # Calculate statistics for each station
    station_stats = pd.DataFrame({
        'station': list(station_data.keys()),
        'mean': [np.mean(station_data[s]) for s in station_data.keys()],
        'median': [np.median(station_data[s]) for s in station_data.keys()],
        'std': [np.std(station_data[s]) for s in station_data.keys()]
    })

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Mean traffic by station
    axes[0, 0].bar(station_stats['station'], station_stats['mean'], color='steelblue', alpha=0.7)
    axes[0, 0].set_title('Average Traffic Volume by Base Station', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Station ID')
    axes[0, 0].set_ylabel('Mean Traffic Volume')
    axes[0, 0].grid(axis='y', alpha=0.3)

    # Plot 2: Distribution of traffic across stations (box plot)
    station_list = []
    for station in sorted(station_data.keys()):
        station_list.extend([(station, val) for val in station_data[station]])
    station_df = pd.DataFrame(station_list, columns=['Station', 'Traffic'])

    # Sample stations for cleaner visualization
    sampled_stations = sorted(np.random.choice(list(station_data.keys()),
                                               size=min(15, len(station_data)),
                                               replace=False))
    station_df_sampled = station_df[station_df['Station'].isin(sampled_stations)]

    sns.boxplot(data=station_df_sampled, x='Station', y='Traffic', ax=axes[0, 1], palette='Set2')
    axes[0, 1].set_title('Traffic Distribution by Station (sampled)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Station ID')
    axes[0, 1].set_ylabel('Traffic Volume')
    axes[0, 1].tick_params(axis='x', rotation=45)

    # Plot 3: Variability by station
    axes[1, 0].bar(station_stats['station'], station_stats['std'], color='coral', alpha=0.7)
    axes[1, 0].set_title('Traffic Variability (Std Dev) by Station', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Station ID')
    axes[1, 0].set_ylabel('Standard Deviation')
    axes[1, 0].grid(axis='y', alpha=0.3)

    # Plot 4: Top 20 most active stations
    top_stations = station_stats.nlargest(20, 'mean')
    axes[1, 1].barh(range(len(top_stations)), top_stations['mean'].values, color='green', alpha=0.6)
    axes[1, 1].set_yticks(range(len(top_stations)))
    axes[1, 1].set_yticklabels([f'Station {s}' for s in top_stations['station'].values])
    axes[1, 1].set_title('Top 20 Most Active Stations', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Mean Traffic Volume')
    axes[1, 1].invert_yaxis()

    plt.tight_layout()
    return fig


def create_temporal_patterns(df):
    """Analyze and visualize temporal patterns (daily, weekly)"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Calculate hourly averages across all beams
    hourly_avg = df.mean(axis=1)

    # Plot 1: Overall time series
    axes[0, 0].plot(hourly_avg.values, linewidth=1.5, color='darkblue', alpha=0.7)
    axes[0, 0].set_title('Average Traffic Volume Over Time (All Beams)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Time (hours)')
    axes[0, 0].set_ylabel('Average Traffic Volume')
    axes[0, 0].grid(alpha=0.3)

    # Add week markers
    for week in range(1, 6):
        axes[0, 0].axvline(x=week*168, color='red', linestyle='--', alpha=0.3, linewidth=1)

    # Plot 2: Daily patterns (average by hour of day)
    hourly_avg_expanded = pd.DataFrame({
        'traffic': hourly_avg.values,
        'hour_of_day': [i % 24 for i in range(len(hourly_avg))]
    })
    hourly_pattern = hourly_avg_expanded.groupby('hour_of_day')['traffic'].mean()

    axes[0, 1].plot(hourly_pattern.index, hourly_pattern.values, marker='o', linewidth=2,
                    markersize=6, color='purple', alpha=0.7)
    axes[0, 1].set_title('Average Daily Traffic Pattern', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Average Traffic Volume')
    axes[0, 1].set_xticks(range(0, 24, 2))
    axes[0, 1].grid(alpha=0.3)
    axes[0, 1].fill_between(hourly_pattern.index, hourly_pattern.values, alpha=0.2, color='purple')

    # Plot 3: Weekly patterns
    weekly_avg = []
    for week in range(5):
        start_idx = week * 168
        end_idx = (week + 1) * 168
        if end_idx <= len(hourly_avg):
            weekly_avg.append(hourly_avg.iloc[start_idx:end_idx].mean())

    axes[1, 0].bar(range(1, len(weekly_avg) + 1), weekly_avg, color='teal', alpha=0.7)
    axes[1, 0].set_title('Average Traffic by Week', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Week')
    axes[1, 0].set_ylabel('Average Traffic Volume')
    axes[1, 0].set_xticks(range(1, len(weekly_avg) + 1))
    axes[1, 0].grid(axis='y', alpha=0.3)

    # Plot 4: Day of week pattern
    hourly_avg_expanded['day_of_week'] = [(i // 24) % 7 for i in range(len(hourly_avg))]
    day_pattern = hourly_avg_expanded.groupby('day_of_week')['traffic'].mean()

    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    axes[1, 1].bar(range(7), day_pattern.values, color='orange', alpha=0.7)
    axes[1, 1].set_title('Average Traffic by Day of Week', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Day of Week')
    axes[1, 1].set_ylabel('Average Traffic Volume')
    axes[1, 1].set_xticks(range(7))
    axes[1, 1].set_xticklabels(day_names)
    axes[1, 1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    return fig


def create_beam_distribution_analysis(df):
    """Analyze distribution of traffic across beams"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Calculate statistics for each beam
    beam_means = df.mean()
    beam_stds = df.std()
    beam_zeros = (df == 0).sum() / len(df) * 100

    # Plot 1: Distribution of mean traffic
    axes[0, 0].hist(beam_means, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0, 0].set_title('Distribution of Mean Traffic Across Beams', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Mean Traffic Volume')
    axes[0, 0].set_ylabel('Number of Beams')
    axes[0, 0].axvline(beam_means.median(), color='red', linestyle='--', linewidth=2,
                      label=f'Median: {beam_means.median():.3f}')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Plot 2: Scatter plot of mean vs std
    axes[0, 1].scatter(beam_means, beam_stds, alpha=0.3, s=20, color='green')
    axes[0, 1].set_title('Traffic Mean vs Variability', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Mean Traffic Volume')
    axes[0, 1].set_ylabel('Standard Deviation')
    axes[0, 1].grid(alpha=0.3)

    # Plot 3: Distribution of zero percentages
    axes[1, 0].hist(beam_zeros, bins=30, color='coral', alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Distribution of Zero Traffic Percentage', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Percentage of Zero Values (%)')
    axes[1, 0].set_ylabel('Number of Beams')
    axes[1, 0].axvline(beam_zeros.median(), color='red', linestyle='--', linewidth=2,
                      label=f'Median: {beam_zeros.median():.1f}%')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Plot 4: Top 30 beams by average traffic
    top_beams = beam_means.nlargest(30)
    axes[1, 1].barh(range(len(top_beams)), top_beams.values, color='purple', alpha=0.6)
    axes[1, 1].set_yticks(range(len(top_beams)))
    axes[1, 1].set_yticklabels(top_beams.index, fontsize=8)
    axes[1, 1].set_title('Top 30 Most Active Beams', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Mean Traffic Volume')
    axes[1, 1].invert_yaxis()
    axes[1, 1].grid(axis='x', alpha=0.3)

    plt.tight_layout()
    return fig


def create_multivariate_analysis(traffic_vol, traffic_mr, traffic_time, traffic_prb):
    """Analyze relationships between different traffic metrics"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Calculate correlations across all beams
    vol_mean = traffic_vol.mean(axis=1)
    mr_mean = traffic_mr.mean(axis=1)
    time_mean = traffic_time.mean(axis=1)
    prb_mean = traffic_prb.mean(axis=1)

    # Plot 1: Volume vs User Count
    axes[0, 0].scatter(mr_mean, vol_mean, alpha=0.5, s=10)
    axes[0, 0].set_title('Throughput Volume vs User Count', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('User Count (MR Number)')
    axes[0, 0].set_ylabel('Throughput Volume')
    axes[0, 0].grid(alpha=0.3)

    # Add correlation coefficient
    corr_vol_mr = np.corrcoef(mr_mean, vol_mean)[0, 1]
    axes[0, 0].text(0.05, 0.95, f'Corr: {corr_vol_mr:.3f}',
                    transform=axes[0, 0].transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 2: Volume vs PRB
    axes[0, 1].scatter(prb_mean, vol_mean, alpha=0.5, s=10, color='green')
    axes[0, 1].set_title('Throughput Volume vs PRB Utilization', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('PRB Utilization')
    axes[0, 1].set_ylabel('Throughput Volume')
    axes[0, 1].grid(alpha=0.3)

    corr_vol_prb = np.corrcoef(prb_mean, vol_mean)[0, 1]
    axes[0, 1].text(0.05, 0.95, f'Corr: {corr_vol_prb:.3f}',
                    transform=axes[0, 1].transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 3: Volume vs Time
    axes[0, 2].scatter(time_mean, vol_mean, alpha=0.5, s=10, color='orange')
    axes[0, 2].set_title('Throughput Volume vs Throughput Time', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Throughput Time')
    axes[0, 2].set_ylabel('Throughput Volume')
    axes[0, 2].grid(alpha=0.3)

    corr_vol_time = np.corrcoef(time_mean, vol_mean)[0, 1]
    axes[0, 2].text(0.05, 0.95, f'Corr: {corr_vol_time:.3f}',
                    transform=axes[0, 2].transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 4: All metrics over time
    norm_vol = vol_mean / vol_mean.max()
    norm_mr = mr_mean / mr_mean.max()
    norm_time = time_mean / time_mean.max()
    norm_prb = prb_mean / prb_mean.max()

    axes[1, 0].plot(norm_vol, label='Volume (normalized)', linewidth=1.5, alpha=0.7)
    axes[1, 0].plot(norm_mr, label='User Count (normalized)', linewidth=1.5, alpha=0.7)
    axes[1, 0].plot(norm_time, label='Time (normalized)', linewidth=1.5, alpha=0.7)
    axes[1, 0].plot(norm_prb, label='PRB (normalized)', linewidth=1.5, alpha=0.7)
    axes[1, 0].set_title('Normalized Traffic Metrics Over Time', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Time (hours)')
    axes[1, 0].set_ylabel('Normalized Value')
    axes[1, 0].legend(loc='upper right', fontsize=9)
    axes[1, 0].grid(alpha=0.3)

    # Plot 5: Correlation matrix
    corr_matrix = np.array([
        [1.0, corr_vol_mr, corr_vol_time, corr_vol_prb],
        [corr_vol_mr, 1.0, np.corrcoef(mr_mean, time_mean)[0, 1], np.corrcoef(mr_mean, prb_mean)[0, 1]],
        [corr_vol_time, np.corrcoef(mr_mean, time_mean)[0, 1], 1.0, np.corrcoef(time_mean, prb_mean)[0, 1]],
        [corr_vol_prb, np.corrcoef(mr_mean, prb_mean)[0, 1], np.corrcoef(time_mean, prb_mean)[0, 1], 1.0]
    ])

    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                xticklabels=['Volume', 'User Count', 'Time', 'PRB'],
                yticklabels=['Volume', 'User Count', 'Time', 'PRB'],
                ax=axes[1, 1], cbar_kws={'label': 'Correlation'})
    axes[1, 1].set_title('Correlation Matrix of Traffic Metrics', fontsize=12, fontweight='bold')

    # Plot 6: Volume efficiency (Volume / User Count)
    efficiency = vol_mean / (mr_mean + 1e-8)
    axes[1, 2].plot(efficiency, linewidth=1.5, color='purple', alpha=0.7)
    axes[1, 2].set_title('Traffic Efficiency Over Time\n(Volume per User)', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Time (hours)')
    axes[1, 2].set_ylabel('Volume / User Count')
    axes[1, 2].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def main():
    """Generate all visualizations"""
    print("🎨 Starting Traffic Forecasting Visualization Suite...")
    print("=" * 60)

    # Create output directory
    output_dir = Path('visualizations')
    output_dir.mkdir(exist_ok=True)
    print(f"📁 Output directory: {output_dir}")

    # Load data
    print("\n📊 Loading data...")
    traffic_vol, traffic_mr, traffic_time, traffic_prb = load_data()
    print(f"   ✓ Loaded data: {traffic_vol.shape[0]} hours × {traffic_vol.shape[1]} beams")

    # Generate visualizations
    print("\n🎨 Generating visualizations...")

    print("   1. Temporal Heatmap...")
    fig1 = create_temporal_heatmap(traffic_vol, "Beam-Level Traffic Volume Heatmap")
    fig1.savefig(output_dir / 'temporal_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close(fig1)
    print("      ✓ Saved: temporal_heatmap.png")

    print("   2. Station Comparison...")
    fig2 = create_station_comparison(traffic_vol)
    fig2.savefig(output_dir / 'station_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig2)
    print("      ✓ Saved: station_comparison.png")

    print("   3. Temporal Patterns...")
    fig3 = create_temporal_patterns(traffic_vol)
    fig3.savefig(output_dir / 'temporal_patterns.png', dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print("      ✓ Saved: temporal_patterns.png")

    print("   4. Beam Distribution Analysis...")
    fig4 = create_beam_distribution_analysis(traffic_vol)
    fig4.savefig(output_dir / 'beam_distribution.png', dpi=300, bbox_inches='tight')
    plt.close(fig4)
    print("      ✓ Saved: beam_distribution.png")

    print("   5. Multivariate Analysis...")
    fig5 = create_multivariate_analysis(traffic_vol, traffic_mr, traffic_time, traffic_prb)
    fig5.savefig(output_dir / 'multivariate_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(fig5)
    print("      ✓ Saved: multivariate_analysis.png")

    print("\n" + "=" * 60)
    print(f"✨ All visualizations saved to {output_dir}/")
    print("=" * 60)

    # Print summary statistics
    print("\n📈 Summary Statistics:")
    print(f"   • Total beams: {traffic_vol.shape[1]}")
    print(f"   • Total hours: {traffic_vol.shape[0]}")
    print(f"   • Avg traffic volume: {traffic_vol.mean().mean():.4f}")
    print(f"   • Median zero percentage: {((traffic_vol == 0).sum() / len(traffic_vol) * 100).median():.1f}%")
    print(f"   • Most active beam: {traffic_vol.mean().idxmax()} (mean: {traffic_vol.mean().max():.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()
