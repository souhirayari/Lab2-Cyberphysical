import numpy as np
import matplotlib.pyplot as plt

def analyze_noise(readings):
    """Analyze noise statistics for a specific LiDAR beam"""
    beam_readings = readings
    
    mean_range = np.mean(beam_readings)
    std_range = np.std(beam_readings)
    
    print(f"2DLiDAR Sensor Error Statistics:")
    print(f"  Mean: {mean_range:.4f} m")
    print(f"  Std Dev: {std_range:.4f} m")
    print(f"  Min: {np.min(beam_readings):.4f} m")
    print(f"  Max: {np.max(beam_readings):.4f} m")
    
    return beam_readings, mean_range, std_range

def plot_noise_distribution(readings, title="Sensor Noise Distribution"):
    """Plot histogram and theoretical Gaussian distribution"""
    plt.figure(figsize=(12, 5))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(readings, bins='auto', density=True, alpha=0.7, color='blue')
    
    mean = np.mean(readings)
    std = np.std(readings)
    
    # Theoretical Gaussian
    x = np.linspace(mean - 4*std, mean + 4*std, 100)
    gaussian = (1/(std * np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mean)/std)**2)
    plt.plot(x, gaussian, 'r-', linewidth=2, label='Theoretical Gaussian')
    
    plt.xlabel('Range (m)')
    plt.ylabel('Probability Density')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Time series
    plt.subplot(1, 2, 2)
    plt.plot(readings, 'b-', alpha=0.6)
    plt.axhline(y=mean, color='r', linestyle='--', label=f'Mean: {mean:.3f}')
    plt.axhline(y=mean+std, color='g', linestyle='--', alpha=0.5, label=f'±1σ: {std:.3f}')
    plt.axhline(y=mean-std, color='g', linestyle='--', alpha=0.5)
    plt.xlabel('Sample Number')
    plt.ylabel('Range (m)')
    plt.title('Time Series')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sensor_noise_analysis.png', dpi=300)
    plt.show()
