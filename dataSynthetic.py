import numpy as np
import matplotlib.pyplot as plt
import csv

# Generate synthetic data
def generate_synthetic_data(num_points=1000,test = False):
    time = np.arange(0, num_points, 1) if not test else np.arange(num_points, 2000, 1)
    amplitude1 = 30
    frequency1 = 0.02
    amplitude2 = 15
    frequency2 = 0.2
    sin_wave = (amplitude1 * np.sin(2 * np.pi * frequency1 * time) + amplitude2 * np.sin(2 * np.pi * frequency2 * time) ) + 50
    
    # Add some random noise
    noise = np.random.normal(0, 10, num_points)
    
    # Combine sine wave and noise
    data = sin_wave + noise
    data = np.round(data,decimals=5)
    
    return time, data

def save_to_csv(filename, time, data):
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['time', 'value'])
        for t, d in zip(time, data):
            writer.writerow([t, d])

def plot_data(time, data):
    """
    Plots the generated data.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(time, data)
    plt.title('Synthetic Sinusoidal Data')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.grid(True)
    plt.savefig('synthetic_data.png')
    plt.show()

if __name__ == '__main__':
    time, data = generate_synthetic_data(test=True)
    save_to_csv('synthetic_data.csv', time, data)
    plot_data(time, data)
    print("Synthetic data generated and saved to synthetic_data.csv")
    print("Plot saved to synthetic_data.png")

    
