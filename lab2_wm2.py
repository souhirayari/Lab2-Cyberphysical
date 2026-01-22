import irsim
import numpy as np
import noise_utilities as nu

env = irsim.make('lab2_wm1_config.yaml')#, save_ani=True)

# Getting the robots
R1 = env.robot_list[0]  # Sans bruit
R2 = env.robot_list[1]  # Avec bruit

# Stockage des données
R1_ranges = []
R2_ranges = []


for i in range(400):
    env.step()
    env.render()
    
    # Capteur Robot 1 (propre)
    lidar = R1.sensors[0]
    ranges1 = lidar.range_data # Distance measurements
    angles = lidar.angle_list # Angle of each beam
    R1_ranges.append(ranges1) 
    
    # Capteur Robot 2 (bruité)
    lidar = R2.sensors[0]
    ranges = lidar.range_data # Distance measurements
    angles = lidar.angle_list # Angle of each beam
    R2_ranges.append(ranges)
    
    if env.done():
        break

env.end()

# Conversion en tableaux NumPy
R1_ranges = np.array(R1_ranges).flatten()
R2_ranges = np.array(R2_ranges).flatten()

error = R2_ranges - R1_ranges
print("\n--- Robot : Capteur sans bruit ---")
nu.analyze_noise(error)

nu.plot_noise_distribution(error, title="Robot 1 - Sans bruit")