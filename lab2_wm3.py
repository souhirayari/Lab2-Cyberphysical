import irsim
import numpy as np
import matplotlib.pyplot as plt
import noise_utilities as nu

env = irsim.make('lab2_wm3_config.yaml')

# Robots
R_ref = env.robot_list[0]   # Référence (sans bruit)
R = env.robot_list[1]       # Robot avec 2 LiDARs

# Stockage
ref_ranges = []
s1_ranges = []
s2_ranges = []

for _ in range(400):
    env.step()
    env.render()

    ref_ranges.append(R_ref.sensors[0].range_data)
    s1_ranges.append(R.sensors[0].range_data)
    s2_ranges.append(R.sensors[1].range_data)

    if env.done():
        break

env.end()

# Conversion NumPy
ref = np.array(ref_ranges).flatten()
s1 = np.array(s1_ranges).flatten()
s2 = np.array(s2_ranges).flatten()

# ----------------------------
# Step 2 – Sensor Fusion
# ----------------------------

# Simple average
avg_simple = (s1 + s2) / 2

# Weighted average (inverse variance)
w1 = 1 / (0.1 ** 2)
w2 = 1 / (0.3 ** 2)
avg_weighted = (w1 * s1 + w2 * s2) / (w1 + w2)

# Errors
err_s1 = s1 - ref
err_s2 = s2 - ref
err_simple = avg_simple - ref
err_weighted = avg_weighted - ref

# ----------------------------
# Noise analysis
# ----------------------------
print("\n--- Sensor 1 (std=0.1) ---")
nu.analyze_noise(err_s1)

print("\n--- Sensor 2 (std=0.3) ---")
nu.analyze_noise(err_s2)

print("\n--- Simple Average ---")
nu.analyze_noise(err_simple)

print("\n--- Weighted Average ---")
nu.analyze_noise(err_weighted)

# ----------------------------
# Plots
# ----------------------------
plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.hist(err_s1, bins=50)
plt.title("Sensor 1 Raw Error")

plt.subplot(2,2,2)
plt.hist(err_s2, bins=50)
plt.title("Sensor 2 Raw Error")

plt.subplot(2,2,3)
plt.hist(err_simple, bins=50)
plt.title("Simple Average Error")

plt.subplot(2,2,4)
plt.hist(err_weighted, bins=50)
plt.title("Weighted Average Error")

plt.tight_layout()
plt.savefig("L2_3_sensor_fusion_analysis.pdf")
plt.show()
