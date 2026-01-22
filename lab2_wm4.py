
import irsim
import map_2d as mp

# Create a map
my_map = mp.Map2D(width=10, height=10, resolution=0.1)

env = irsim.make('lab2_wm4_config.yaml')  # , save_ani=True)
robot = env.robot_list[0]

for i in range(500):
    env.step()
    env.render()

    lidar = robot.sensors[0]
    ranges = lidar.range_data     # Distance measurements
    angles = lidar.angle_list    # Angle of each beam

    st = robot._state
    my_map.update_from_scan(
        st[0][0],
        st[1][0],
        st[2][0],
        ranges,
        angles
    )

    if env.done():
        break

my_map.save_as_png("map_output.png")
env.end()
