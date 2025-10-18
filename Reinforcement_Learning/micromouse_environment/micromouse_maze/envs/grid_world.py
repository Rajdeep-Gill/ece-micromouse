from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np


class Actions(Enum):
    right = 0
    up = 1
    left = 2
    down = 3


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60} 
    
    def __init__(self, render_mode=None, size=5, maze_walls=None, target_cells=None, start_position=None):
        self.size = size  
        self.window_size = 512
        
        # Target can be a single cell or multiple cells (for goal regions)
        self.target_cells = target_cells
        
        self.start_position = start_position
        
        self.current_velocity = 0  # Speed: 0 (stopped), 1 (slow), 2 (medium), 3 (fast)
        self.current_direction = None  # Track which direction agent is moving
        self.max_velocity = 3  # Maximum speed
        self.acceleration = 1  # How much speed increases per consecutive move
        
        self.elapsed_time = 0.0  
        self.num_turns = 0  

        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "target": spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )

        # We have 4 actions, corresponding to "right", "up", "left", "down", "right"
        self.action_space = spaces.Discrete(4)

        self._action_to_direction = {
            Actions.right.value: np.array([1, 0]),    # Move right (increase x)
            Actions.up.value: np.array([0, -1]),      # Move up (decrease y)
            Actions.left.value: np.array([-1, 0]),    # Move left (decrease x)
            Actions.down.value: np.array([0, 1]),     # Move down (increase y)
        }

        self.walls = {}
        for row in range(size):
            for col in range(size):
                self.walls[(col, row)] = {
                    'right': False,
                    'up': False,
                    'left': False,
                    'down': False
                }
        
        # outer boundary walls
        for row in range(size):
            self.walls[(0, row)]['left'] = True       # Left border
            self.walls[(size-1, row)]['right'] = True # Right border
        for col in range(size):
            self.walls[(col, 0)]['up'] = True         # Top border (row 0)
            self.walls[(col, size-1)]['down'] = True  # Bottom border (row size-1)
        
        # custom maze walls if provided
        if maze_walls is not None:
            self._apply_maze_walls(maze_walls)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.window = None
        self.clock = None
    
    def _apply_maze_walls(self, maze_walls):
        for wall_def in maze_walls:
            if len(wall_def) == 2:
                first, second = wall_def
                if isinstance(second, str):
                    # Format: ((x, y), 'direction')
                    pos, direction = first, second
                    self.walls[pos][direction] = True
                    # Also set the corresponding wall on the adjacent cell
                    opposite = {'right': 'left', 'left': 'right', 'up': 'down', 'down': 'up'}
                    dx, dy = 0, 0
                    if direction == 'right': dx = 1
                    elif direction == 'left': dx = -1
                    elif direction == 'up': dy = -1  # up means smaller y (toward top)
                    elif direction == 'down': dy = 1  # down means larger y (toward bottom)
                    adjacent_pos = (pos[0] + dx, pos[1] + dy)
                    if adjacent_pos in self.walls:
                        self.walls[adjacent_pos][opposite[direction]] = True
                else:
                    # Format: ((x1, y1), (x2, y2)) - wall between two cells
                    x1, y1 = first
                    x2, y2 = second
                    # Determine direction based on coordinate system where y increases downward
                    if x2 == x1 + 1 and y2 == y1:  # cell2 is to the right of cell1
                        self.walls[(x1, y1)]['right'] = True
                        self.walls[(x2, y2)]['left'] = True
                    elif x2 == x1 - 1 and y2 == y1:  # cell2 is to the left of cell1
                        self.walls[(x1, y1)]['left'] = True
                        self.walls[(x2, y2)]['right'] = True
                    elif y2 == y1 + 1 and x2 == x1:  # cell2 is below cell1 (down)
                        self.walls[(x1, y1)]['down'] = True
                        self.walls[(x2, y2)]['up'] = True
                    elif y2 == y1 - 1 and x2 == x1:  # cell2 is above cell1 (up)
                        self.walls[(x1, y1)]['up'] = True
                        self.walls[(x2, y2)]['down'] = True

    def _get_obs(self):
        return {"agent": self._agent_location, "target": self._target_location}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            ),
            "elapsed_time": self.elapsed_time,
            "num_turns": self.num_turns,
            "velocity": self.current_velocity
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # agent's starting location
        if self.start_position is not None:
            self._agent_location = np.array(self.start_position, dtype=int)
        else:
            self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        # target location(s)
        if self.target_cells is not None:
            self._target_cells_list = [np.array(cell, dtype=int) for cell in self.target_cells]
            self._target_location = self._target_cells_list[0]
        else:
            self._target_location = self._agent_location
            while np.array_equal(self._target_location, self._agent_location):
                self._target_location = self.np_random.integers(
                    0, self.size, size=2, dtype=int
                )
            self._target_cells_list = [self._target_location]
        
        # reset continuous movement state
        self.elapsed_time = 0.0
        self.num_turns = 0
        self.current_velocity = 0
        self.current_direction = None

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        direction = self._action_to_direction[action]
        
        action_names = {0: 'right', 1: 'up', 2: 'left', 3: 'down'}
        action_name = action_names[action]
        
        # turn detected
        if self.current_direction is not None and self.current_direction != action:
            self.num_turns += 1
            self.current_velocity = 0  # Reset velocity on turn
        
        # Update current direction
        self.current_direction = action
        
        # Calculate time cost based on velocity
        # Lower velocity = more time per move
        # Higher velocity = less time per move
        if self.current_velocity == 0:
            time_cost = 1.0  # Starting from stop
        elif self.current_velocity == 1:
            time_cost = 0.7  # Moving slowly
        elif self.current_velocity == 2:
            time_cost = 0.4  # Moving medium speed
        else:  # velocity == 3
            time_cost = 0.2  # Moving fast
        
        # turn penalty (turning takes extra time)
        if self.num_turns > 0 and self.current_velocity == 0:
            time_cost += 0.5  # Extra time to turn
        
        # wall in that direction
        current_pos = tuple(self._agent_location)
        can_move = not self.walls[current_pos][action_name]
        
        if can_move:
            # no wall, so we can move
            new_location = self._agent_location + direction
            self._agent_location = np.clip(new_location, 0, self.size - 1)
            
            # increase velocity (acceleration) up to max
            self.current_velocity = min(self.current_velocity + self.acceleration, self.max_velocity)
        else:
            # Hit a wall - stop completely
            self.current_velocity = 0
            time_cost += 0.3  # Penalty for hitting wall
        
        self.elapsed_time += time_cost
            
        # Check if goal reached
        terminated = any(np.array_equal(self._agent_location, target) 
                        for target in self._target_cells_list)
        
        # reward function: time and turn optimized
        if terminated:
            time_bonus = max(0, 100 - self.elapsed_time)
            turn_penalty = self.num_turns * 2
            reward = time_bonus - turn_penalty
        else:
            # small negative reward each step to encourage faster completion
            reward = -0.1
        
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = (
            self.window_size / self.size
        ) 

        # target(s) - all target cells in green
        for target_cell in self._target_cells_list:
            pygame.draw.rect(
                canvas,
                (0, 200, 0),  # Green for goal region
                pygame.Rect(
                    pix_square_size * target_cell,
                    (pix_square_size, pix_square_size),
                ),
            )
        # agent
        # Color changes based on velocity: stopped=blue, slow=cyan, medium=purple, fast=magenta
        velocity_colors = {
            0: (0, 0, 255),      # Blue (stopped)
            1: (0, 200, 255),    # Cyan (slow)
            2: (150, 0, 255),    # Purple (medium)
            3: (255, 0, 200),    # Magenta (fast)
        }
        agent_color = velocity_colors.get(self.current_velocity, (0, 0, 255))
        
        pygame.draw.circle(
            canvas,
            agent_color,
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        # walls
        wall_color = (0, 0, 0)  # Black walls
        wall_width = 5
        
        for row in range(self.size):
            for col in range(self.size):
                pos = (col, row)
                cell_walls = self.walls[pos]
                
                # right wall 
                if cell_walls['right']:
                    start_pos = ((col + 1) * pix_square_size, row * pix_square_size)
                    end_pos = ((col + 1) * pix_square_size, (row + 1) * pix_square_size)
                    pygame.draw.line(canvas, wall_color, start_pos, end_pos, width=wall_width)
                
                # up wall 
                if cell_walls['up']:
                    start_pos = (col * pix_square_size, row * pix_square_size)
                    end_pos = ((col + 1) * pix_square_size, row * pix_square_size)
                    pygame.draw.line(canvas, wall_color, start_pos, end_pos, width=wall_width)
                
                # left wall 
                if cell_walls['left']:
                    start_pos = (col * pix_square_size, row * pix_square_size)
                    end_pos = (col * pix_square_size, (row + 1) * pix_square_size)
                    pygame.draw.line(canvas, wall_color, start_pos, end_pos, width=wall_width)
                
                # down wall 
                if cell_walls['down']:
                    start_pos = (col * pix_square_size, (row + 1) * pix_square_size)
                    end_pos = ((col + 1) * pix_square_size, (row + 1) * pix_square_size)
                    pygame.draw.line(canvas, wall_color, start_pos, end_pos, width=wall_width)

        if self.render_mode == "human":
            # copy drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # ensure that human-rendering occurs at the predefined framerate.
            # automatically add a delay to keep the framerate stable.
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
