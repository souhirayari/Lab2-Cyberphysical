import irsim

env = irsim.make('.\lab2_wm1_config.yaml')

robot_clean = env.robot_list[0]
robot_noisy = env.robot_list[1]


print("Simulation démarrée...")
print("Robot 1 : LiDAR sans bruit")
print("Robot 2 : LiDAR avec bruit")
# Boucle de simulation
for step in range(400):
    env.step()
    env.render()

    # Accéder aux données LiDAR (juste pour vérifier)
    lidar1 = robot_clean.sensors[0]
    lidar2 = robot_noisy.sensors[0]

    if step % 50 == 0:
        print(f"\nStep {step}")
        print("Robot 1 (clean) - première distance :", lidar1.range_data[0])
        print("Robot 2 (noisy) - première distance :", lidar2.range_data[0])

    if env.done():
        break

env.end()
print("Simulation terminée.")

