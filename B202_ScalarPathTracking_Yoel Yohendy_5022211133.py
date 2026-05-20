# %%
import os
import time
import math
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# 1. Setup Connection
client = RemoteAPIClient()
sim = client.require('sim')


# 2. Start Simulation
sim.startSimulation()
print("Simulation Started")

# helper function for tranformation matrix
def transformMat(alpha, beta, gamma, tx, ty, tz):
    # 1. Individual Rotation Matrices (3x3)
    rotx = np.array([
        [1, 0, 0],
        [0, math.cos(alpha), -math.sin(alpha)],
        [0, math.sin(alpha),  math.cos(alpha)]
        ])
    roty = np.array([
        [ math.cos(beta), 0, math.sin(beta)],
        [0, 1, 0],
        [-math.sin(beta), 0, math.cos(beta)]
        ])
    rotz = np.array([
        [math.cos(gamma), -math.sin(gamma), 0],
        [math.sin(gamma),  math.cos(gamma), 0],
        [0,0,1]
        ])
    # 2. Total Rotation Matrix (R_total, 3x3)
    rot_total = np.matmul(rotx, roty)
    rot_total = np.matmul(rot_total, rotz)
    # 3. Translation Vector (t, 3x1)
    trans_vector = np.array([
                    [tx],
                    [ty],
                    [tz]
                    ])
    # 4. Create the 3x4 Transformation Matrix
    R_t_3x4  = np.hstack((rot_total, trans_vector))
    # 5. Create the Homogeneous Row [0 0 0 1] (1x4)
    homogeneous_row = np.array([[0, 0, 0, 1]])
    # 6. Vertically stack to create the 4x4 Homogeneous Transformation Matrix
    transform_matrix_4x4 = np.vstack((R_t_3x4, homogeneous_row))
    return transform_matrix_4x4


# 3. Simple Test: Post a message to CoppeliaSim status bar
sim.addLog(1, "Hello from Python!")
p3dx = sim.getObject("/PioneerP3DX")
p3dx_rw = sim.getObject("/PioneerP3DX/rightMotor")
p3dx_lw = sim.getObject("/PioneerP3DX/leftMotor")
LH_Handle = sim.getObject("/LH")
perp_Handle = sim.getObject("/Perp")
path_Handle = []
for i in range(0, 22):
    path_Handle.append(sim.getObject(f"/p[{i}]"))

rw = 0.195/2
rb = 0.318/2
d = 0.05

dt = 0.01
LH_distance = 1

# MAPPING SETUP
sensor_indices = [0, 3, 4, 7]
sensors = []
for idx in sensor_indices:
    h = sim.getObject(f"/PioneerP3DX/ultrasonicSensor[{idx}]")
    tx, ty, tz = sim.getObjectPosition(h, p3dx)
    ax, ay, az = sim.getObjectOrientation(h, p3dx)
    T = transformMat(ax, ay, az, tx, ty, tz)
    sensors.append((h, T))

def rotz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=float)

# MAPPING lists
path_world = []
hits_world = []

# %%
try:
    # 4. Main Loop (Run for 10 seconds)
    start_time = time.time()
    elapsed_prev = 0.0
    while (time.time() - start_time) < 45:
        
        # Example: Print elapsed time
        elapsed = time.time() - start_time

        # time difference
        dt = elapsed - elapsed_prev
        elapsed_prev = elapsed

        # Get Pose of p3dx
        p3dx_position = sim.getObjectPosition(p3dx, sim.handle_world)
        p3dx_orientation = sim.getObjectOrientation(p3dx, sim.handle_world)
        
        path_world.append((p3dx_position[0], p3dx_position[1]))
        
        # MAPPING
        for h, T in sensors:
            try:
                result, dist, pt, obj, normal = sim.handleProximitySensor(h)
            except Exception:
                result = 0

            if result > 0:
                v_sensor = np.array([[float(pt[0])], [float(pt[1])], [float(pt[2])], [1.0]])
                v_body = T @ v_sensor
                p_body = v_body[0:3, 0]
                p_world = rotz(p3dx_orientation[2]) @ p_body + np.array([p3dx_position[0], p3dx_position[1], 0.0])
                hits_world.append((float(p_world[0]), float(p_world[1])))

        #  Calculate LH position wrt the world
        T_matrix = transformMat(p3dx_orientation[0], p3dx_orientation[1], p3dx_orientation[2], p3dx_position[0], p3dx_position[1], p3dx_position[2])
        LH_position_to_world = np.matmul(T_matrix, np.array([[LH_distance], [0], [0], [1]]))
        # delete 4th component
        LH_position_to_world = LH_position_to_world[:3, :]

        # Get path points positions
        path_points = []
        for i in range(0, 22):
            path_point_position = sim.getObjectPosition(path_Handle[i], sim.handle_world)
            path_points.append(path_point_position)
            
        # Check if we have reached the final point (P[21])
        dist_to_end = math.sqrt((p3dx_position[0] - path_points[-1][0])**2 + (p3dx_position[1] - path_points[-1][1])**2)
        if dist_to_end < 0.25:
            print("\nReached the final point p[21]! Stopping...")
            break

        # Find closest raw path point as a fallback
        distances_to_path_points = []
        for i in range(0, 22):
            dist = math.sqrt((LH_position_to_world[0,0] - path_points[i][0])**2 + (LH_position_to_world[1,0] - path_points[i][1])**2 + (LH_position_to_world[2,0] - path_points[i][2])**2)
            distances_to_path_points.append(dist)
        closest_index = distances_to_path_points.index(min(distances_to_path_points))
        
        # 1. Iterate over all segments to find valid scalar projections (Open Path: no loop back to p[0])
        valid_proj_points = []
        for i in range(0, 21): # 21 segments for 22 points
            A_pos = np.array(path_points[i]).reshape((3,1))
            B_pos = np.array(path_points[i+1]).reshape((3,1))
            
            # 2. Vector A -> B and A -> LH
            vec_AB = B_pos - A_pos
            vec_ALH = LH_position_to_world - A_pos
            
            norm_AB_sq = np.linalg.norm(vec_AB)**2
            if norm_AB_sq == 0:
                continue
                
            # 3. Calculate scalar projection t
            scalar_proj = np.dot(vec_ALH.flatten(), vec_AB.flatten()) / norm_AB_sq
            
            # 4. Eliminate projections outside the segment (t < 0 or t > 1)
            if 0.0 <= scalar_proj <= 1.0:
                # 5. List valid scalar projection points
                scalar_proj_point = A_pos + scalar_proj * vec_AB
                valid_proj_points.append(scalar_proj_point)
                
        # 6. Choose the closest valid scalar projection point to the Lookahead (LH)
        if len(valid_proj_points) > 0:
            distances_to_valid_projs = []
            for pt in valid_proj_points:
                dist = math.sqrt((LH_position_to_world[0,0] - pt[0,0])**2 + (LH_position_to_world[1,0] - pt[1,0])**2 + (LH_position_to_world[2,0] - pt[2,0])**2)
                distances_to_valid_projs.append(dist)
            closest_proj_index = distances_to_valid_projs.index(min(distances_to_valid_projs))
            desired_position = valid_proj_points[closest_proj_index].flatten().tolist()
        else:
            # Fallback: if no valid projection exists (e.g. past the end of the track), aim for closest path point
            desired_position = path_points[closest_index]

        # Transformation matrix robot w.r.t world (Using Z angle rotation)
        T_world_robot = transformMat(0, 0, p3dx_orientation[2], p3dx_position[0], p3dx_position[1], p3dx_position[2])
        # Desired position wrt robot
        desired_position_wrt_robot = np.linalg.inv(T_world_robot) @ np.array([desired_position[0], desired_position[1], desired_position[2], 1])

        # Error calculation
        ed = math.sqrt(desired_position_wrt_robot[0]**2 + desired_position_wrt_robot[1]**2)
        eh = math.atan2(desired_position_wrt_robot[1], desired_position_wrt_robot[0])

        # calc body speed
        vx = 0.3*ed
        wx = 0.9*eh

        # calc wheel speeds
        wr_vel = (vx + (rb*wx)/2)/rw   
        wl_vel = (vx - (rb*wx)/2)/rw

        # Actuate wheel speeds
        sim.setJointTargetVelocity(p3dx_rw, wr_vel)
        sim.setJointTargetVelocity(p3dx_lw, wl_vel)

        # Set position of LH point
        sim.setObjectPosition(LH_Handle, sim.handle_world, LH_position_to_world.flatten().tolist())
        sim.setObjectPosition(perp_Handle, sim.handle_world, desired_position)
        

finally:
    # 5. Stop Simulation safely
    sim.stopSimulation()
    print("\nSimulation Stopped")

# ====== Plotting Results ======
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")

path_world = np.array(path_world) if path_world else np.zeros((0,2))
hits_world = np.array(hits_world) if hits_world else np.zeros((0,2))

plt.figure(figsize=(8, 6))
if len(hits_world):
    plt.scatter(hits_world[:, 0], hits_world[:, 1],
                s=14, marker='o', color='tab:red', alpha=0.9,
                label="Ultrasonic hits")
if len(path_world):
    plt.plot(path_world[:, 0], path_world[:, 1],
             linewidth=2.2, linestyle='-',
             color='tab:blue',
             label="Robot path")

plt.axis('equal')
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlabel("World X (m)")
plt.ylabel("World Y (m)")
plt.title("Path Tracking & Mapping (Open Path)")
plt.legend()

png_name = os.path.join(OUT_DIR, f"mapping_{stamp}.png")
plt.savefig(png_name, dpi=300, bbox_inches="tight")
print(f"[SAVED] {png_name}")
plt.show()

# %%
