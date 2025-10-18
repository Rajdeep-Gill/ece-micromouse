"""Quick test script to verify the maze environment works"""
import gymnasium as gym
import time

import micromouse_maze
from maze_configs import (
  MICROMOUSE_MAZE_8x8_1,
  MICROMOUSE_MAZE_9x9_1
)

# COORDINATE SYSTEM: (0,0) is TOP-LEFT corner, x increases RIGHT, y increases DOWN
# For micromouse maze: top-left corner is (0, 0), bottom-left is (0, 7)
START_POSITION = (0, 7) # (0, 8) 

END_POSITIONS = [(3, 3), (4, 3), (3, 4), (4, 4)] # [(7, 0), (8, 0), (7, 1), (8, 1)]  # Top right 4 cells

SELECTED_MAZE = MICROMOUSE_MAZE_8x8_1 # MICROMOUSE_MAZE_9x9_1
GRID_SIZE = 8 # 9

# 1 = up, 0 = right, 3 = down, 2 = left
path = [
    1, 
    0,
    3,
    0,
    1,
    0,
    3,
    0,
    1,
    0,
    1,
    1,
    1,
    2 
]


env = gym.make(
    'micromouse_maze/GridWorld-v0',
    size=GRID_SIZE,
    render_mode='human',
    maze_walls=SELECTED_MAZE,
    start_position=START_POSITION,
    target_cells=END_POSITIONS
)

env.reset()

print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")


action_names = {0: 'right', 1: 'up', 2: 'left', 3: 'down'}
MAX_STEPS = 1000
print(f"Running for {MAX_STEPS} steps")
for i in range(MAX_STEPS):
    action = path[i] if i < len(path) else env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    action_name = action_names[action]
    
    time.sleep(0.5)
    if (i + 1) % 10 == 0:
        print(f"Step {i+1}: pos={obs['agent']}, vel={info['velocity']}, time={info['elapsed_time']:.2f}, turns={info['num_turns']}, reward={reward:.2f}")
    
    if terminated:
        print(f"\nGoal reached")
        print(f"  Total steps: {i+1}")
        print(f"  Total time: {info['elapsed_time']:.2f}")
        print(f"  Total turns: {info['num_turns']}")
        print(f"  Final velocity: {info['velocity']}")
        print(f"  Final reward: {reward:.2f}")
        break

env.close()

