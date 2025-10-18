import gymnasium as gym
import time
import micromouse_maze
from path_feature_learning import (
    PathPerformancePredictor,
    find_optimal_path_with_ml,
    PathGenerator,
    PathSimulator,
)
from maze_configs import MICROMOUSE_MAZE_9x9_1

START = (0, 8)  # Bottom-left corner
GOAL = [(7, 0), (8, 0), (7, 1), (8, 1)]  # Top-right 2x2


def find_best_path_in_my_maze():
    """Apply the trained ML model to find the optimal path"""

    # Choose which maze to use
    SELECTED_MAZE = MICROMOUSE_MAZE_9x9_1  # or COMPLEX_MAZE, or your own!

    print("=" * 70)
    print("FINDING OPTIMAL PATH WITH ML MODEL")
    print("=" * 70)
    print(f"\nMaze size: 9x9")
    print(f"Start: {START}")
    print(f"Goal: {GOAL}")
    print(f"Number of walls: {len(SELECTED_MAZE)}")

    # Load the trained model
    predictor = PathPerformancePredictor()
    try:
        predictor.load("path_predictor_model.pkl")
        print("\n[SUCCESS] Model loaded successfully!")
    except FileNotFoundError:
        print(
            "\n[ERROR] Model not found! Run demo_feature_learning.py first to train the model."
        )
        return

    # Find the optimal path
    print("\nGenerating and evaluating ALL possible paths...")
    optimal_path, predicted_time = find_optimal_path_with_ml(
        maze_walls=SELECTED_MAZE, size=9, start=START, goal=GOAL, model=predictor
    )

    # Print the result in a readable format
    print("\n" + "=" * 70)
    print("OPTIMAL PATH FOUND!")
    print("=" * 70)

    print(f"\nPath as coordinates:")
    print(f"  {optimal_path}")

    print(f"\nPath as actions:")
    actions = path_to_actions(optimal_path)
    print(f"  {actions}")

    print(f"\nPath as readable directions:")
    readable = path_to_readable(optimal_path)
    print(f"  {readable}")

    return optimal_path, predicted_time


def path_to_actions(path):
    actions = []
    for i in range(1, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]

        if dx == 1:
            actions.append(0)  # Right
        elif dx == -1:
            actions.append(2)  # Left
        elif dy == -1:
            actions.append(1)  # Up
        elif dy == 1:
            actions.append(3)  # Down

    return actions


def path_to_readable(path):
    directions = []
    for i in range(1, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]

        if dx == 1:
            directions.append("R")
        elif dx == -1:
            directions.append("L")
        elif dy == -1:
            directions.append("U")
        elif dy == 1:
            directions.append("D")

    if not directions:
        return ""

    grouped = []
    current = directions[0]
    count = 1

    for d in directions[1:]:
        if d == current:
            count += 1
        else:
            grouped.append(f"{count}{current}")
            current = d
            count = 1
    grouped.append(f"{count}{current}")

    return " ".join(grouped)


def visualize_path(
    maze_walls, size, start, goal, path, title="Path Visualization", delay=0.1
):
    """Visualize a path being executed in the environment"""

    print(f"\n{'=' * 70}")
    print(f"{title}")
    print(f"{'=' * 70}")
    print(f"Path length: {len(path)} steps")
    print(f"Path: {path_to_readable(path)}")
    print("\nStarting visualization (close window to continue)...")

    # Create environment with rendering
    env = gym.make(
        "micromouse_maze/GridWorld-v0",
        size=size,
        render_mode="human",
        maze_walls=maze_walls,
        target_cells=goal,
        start_position=start,
    )

    # Reset to starting position
    observation, info = env.reset()
    env.render()
    time.sleep(1.0)  # Pause at start

    # Convert path to actions and execute
    actions = path_to_actions(path)

    total_time = 0
    total_turns = 0

    time.sleep(3)

    for i, action in enumerate(actions):
        observation, reward, terminated, truncated, info = env.step(action)
        env.render()

        total_time = info.get("elapsed_time", 0)
        total_turns = info.get("num_turns", 0)
        velocity = info.get("velocity", 0)

        # Print step info
        action_names = ["RIGHT", "UP", "LEFT", "DOWN"]
        print(
            f"Step {i+1}/{len(actions)}: {action_names[action]} | "
            f"Velocity: {velocity} | Time: {total_time:.2f} | Turns: {total_turns}"
        )

        time.sleep(delay)

        if terminated:
            print(f"\n[SUCCESS] Reached goal!")
            print(f"Final time: {total_time:.2f}")
            print(f"Total turns: {total_turns}")
            break

    time.sleep(2.0)
    env.close()

    return total_time, total_turns


def compare_paths_visually():

    # Configuration
    SELECTED_MAZE = MICROMOUSE_MAZE_9x9_1
    SIZE = 9

    print("=" * 70)
    print("PATH COMPARISON: Shortest path vs ML predicted path")
    print("=" * 70)
    print(f"\nMaze size: {SIZE}x{SIZE}")
    print(f"Start: {START}")
    print(f"Goal: {GOAL}")
    print(f"Number of walls: {len(SELECTED_MAZE)}")

    print("\n Shortest path (Dijkstra)...")
    generator = PathGenerator(SELECTED_MAZE, SIZE)
    shortest_path = generator.dijkstra_shortest_path(START, GOAL)

    if not shortest_path:
        print("[ERROR] No path found!")
        return

    print(f"  Shortest path: {len(shortest_path)} steps")
    print(f"  Path: {path_to_readable(shortest_path)}")

    # Simulate to get metrics
    simulator = PathSimulator()
    shortest_sim = simulator.simulate(shortest_path)
    print(f"  Predicted time: {shortest_sim['total_time']:.2f}")
    print(f"  Predicted turns: {shortest_sim['num_turns']}")

    print("\n ML predicted path...")
    predictor = PathPerformancePredictor()
    try:
        predictor.load("path_predictor_model.pkl")
        print("  Model loaded successfully!")
    except FileNotFoundError:
        print("\n[ERROR] Model not found! Run demo_feature_learning.py first.")
        return

    ml_predicted_path, predicted_time = find_optimal_path_with_ml(
        maze_walls=SELECTED_MAZE,
        size=SIZE,
        start=START,
        goal=GOAL,
        model=predictor,
        # Now generates ALL possible paths instead of a fixed number
    )

    print(f"\n  ML predicted path: {len(ml_predicted_path)} steps")
    print(f"  Path: {path_to_readable(ml_predicted_path)}")

    # Simulate to get metrics
    ml_predicted_sim = simulator.simulate(ml_predicted_path)
    print(f"  Predicted time: {ml_predicted_sim['total_time']:.2f}")
    print(f"  Predicted turns: {ml_predicted_sim['num_turns']}")

    # =========================================================================
    # STEP 3: Visualize both paths
    # =========================================================================
    print("\n Rendering paths...")

    # Show comparison
    print("\n Comparison:")
    print(f"\n Shortest path (Dijkstra):")
    print(f"  Steps: {len(shortest_path)}")
    print(f"  Turns: {shortest_sim['num_turns']}")
    print(f"  Time: {shortest_sim['total_time']:.2f}")
    print(f"  Path: {path_to_readable(shortest_path)}")

    print(f"\n ML predicted path:")
    print(f"  Steps: {len(ml_predicted_path)}")
    print(f"  Turns: {ml_predicted_sim['num_turns']}")
    print(f"  Time: {ml_predicted_sim['total_time']:.2f}")
    print(f"  Path: {path_to_readable(ml_predicted_path)}")

    time_diff = shortest_sim["total_time"] - ml_predicted_sim["total_time"]
    if time_diff > 0:
        print(
            f"\n ML predicted path is {time_diff:.2f} time units FASTER ({time_diff/shortest_sim['total_time']*100:.1f}% improvement)"
        )
    else:
        print(f"\n Shortest path is already optimal!")

    # Visualize shortest path
    print("\n Visualizing shortest path...")
    shortest_actual_time, shortest_actual_turns = visualize_path(
        SELECTED_MAZE,
        SIZE,
        START,
        GOAL,
        shortest_path,
        title="Shortest path (Dijkstra)",
        delay=0.15,
    )

    # Visualize ML predicted path
    print("\n Visualizing ML predicted path...")
    ml_predicted_actual_time, ml_predicted_actual_turns = visualize_path(
        SELECTED_MAZE,
        SIZE,
        START,
        GOAL,
        ml_predicted_path,
        title="ML Predicted Path",
        delay=0.15,
    )

    # Final comparison
    print("\n" + "=" * 70)
    print("Performance (from visualization)")
    print("=" * 70)
    print(f"\n Shortest path:")
    print(f"  Steps: {len(shortest_path)}")
    print(f"  Turns: {shortest_actual_turns}")
    print(f"  Time:  {shortest_actual_time:.2f} time units")

    print(f"\n ML predicted path:")
    print(f"  Steps: {len(ml_predicted_path)}")
    print(f"  Turns: {ml_predicted_actual_turns}")
    print(f"  Time:  {ml_predicted_actual_time:.2f} time units")

    time_saved = shortest_actual_time - ml_predicted_actual_time
    step_diff = len(ml_predicted_path) - len(shortest_path)
    turn_diff = shortest_actual_turns - ml_predicted_actual_turns

    print(f" \n Summary:")
    print(
        f" Time saved: {time_saved:.2f} units ({time_saved/shortest_actual_time*100:.1f}% faster)"
    )
    print(
        f" Difference in steps (ml predicted path - shortest path): {step_diff:+d} steps"
    )
    print(
        f" Difference in turns (ml predicted path - shortest path): {turn_diff:+d} turns"
    )

    print("\n" + "=" * 70)
    print("Visualization complete!")
    print("=" * 70)


if __name__ == "__main__":
    compare_paths_visually()
