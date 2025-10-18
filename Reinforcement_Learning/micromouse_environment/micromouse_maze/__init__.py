from gymnasium.envs.registration import register

register(
    id="micromouse_maze/GridWorld-v0",
    entry_point="micromouse_maze.envs:GridWorldEnv",
)
