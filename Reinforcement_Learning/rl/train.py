"""
Demonstration: Feature-Based Path Learning

This script demonstrates the complete pipeline:
1. Generate training data from the micromouse maze
2. Train ML model to predict fast paths
3. Use model to find optimal path
4. Compare with baseline
"""

from path_feature_learning import (
    TrainingDataGenerator,
    PathPerformancePredictor,
    find_optimal_path_with_ml,
    PathSimulator,
    PathGenerator
)
from maze_configs import MICROMOUSE_MAZE_8x8_1
import pandas as pd

# Configuration
GRID_SIZE = 8
START_POSITION = (0, 7)  # Bottom-left
TARGET_CELLS = [(3, 3), (4, 3), (3, 4), (4, 4)]  # Center 4 cells
MAZE_WALLS = MICROMOUSE_MAZE_8x8_1

def main():
    generator = TrainingDataGenerator()
    training_data = generator.generate_from_maze(
        maze_walls=MAZE_WALLS,
        size=GRID_SIZE,
        start=START_POSITION,
        goal=TARGET_CELLS
    )
    
    print("\nTraining Data Statistics:")
    print("-"*70)
    print(f"Total paths generated: {len(training_data)}")
    print(f"Paths faster than baseline: {training_data['is_faster_than_baseline'].sum()}")
    print(f"Average time: {training_data['actual_time'].mean():.2f}")
    print(f"Best time: {training_data['actual_time'].min():.2f}")
    print(f"Baseline time: {training_data['baseline_time'].iloc[0]:.2f}")
    print(f"Best improvement: {training_data['time_improvement'].max():.2f}")
    
    # Show feature correlations
    print("\nTop Features Correlated with Fast Paths:")
    print("-"*70)
    correlations = training_data.corr()['actual_time'].sort_values()
    for feature, corr in list(correlations.items())[:8]:
        if feature not in ['actual_time', 'baseline_time', 'time_improvement']:
            print(f"  {feature:30s}: {corr:+.3f}")
    

    model = PathPerformancePredictor()
    model.train(training_data)
    
    # Save model
    model.save('path_predictor_model.pkl')
    
    best_path, predicted_time = find_optimal_path_with_ml(
        maze_walls=MAZE_WALLS,
        size=GRID_SIZE,
        start=START_POSITION,
        goal=TARGET_CELLS,
        model=model,
    )

    path_gen = PathGenerator(MAZE_WALLS, GRID_SIZE)
    baseline_path = path_gen.dijkstra_shortest_path(START_POSITION, TARGET_CELLS)
    
    simulator = PathSimulator()
    baseline_sim = simulator.simulate(baseline_path)
    best_sim = simulator.simulate(best_path)
    
    print("\nBaseline path (Dijkstra Shortest):")
    print(f"  Length: {len(baseline_path)-1} steps")
    print(f"  Turns: {baseline_sim['num_turns']}")
    print(f"  Time: {baseline_sim['total_time']:.2f}")
    print(f"  Avg Velocity: {baseline_sim['avg_velocity']:.2f}")
    
    print("\nML-predicted optimal path:")
    print(f"  Length: {len(best_path)-1} steps")
    print(f"  Turns: {best_sim['num_turns']}")
    print(f"  Time: {best_sim['total_time']:.2f}")
    print(f"  Avg Velocity: {best_sim['avg_velocity']:.2f}")
    
    print("\nComparison:")
    step_diff = len(best_path) - len(baseline_path)
    turn_diff = baseline_sim['num_turns'] - best_sim['num_turns']
    time_diff = baseline_sim['total_time'] - best_sim['total_time']
    
    print(f"  Step difference: {step_diff:+d} ({'more' if step_diff > 0 else 'fewer'} steps)")
    print(f"  Turn reduction: {turn_diff:+d} turns")
    print(f"  Time saved: {time_diff:+.2f} time units ({time_diff/baseline_sim['total_time']*100:.1f}%)")
    
    if time_diff > 0:
        print(f"\nML found a path that is {time_diff:.2f} time units faster")
        print(f"   Key insight: {abs(step_diff)} {'more' if step_diff > 0 else 'fewer'} steps")
        print(f"                but {turn_diff} fewer turns = faster overall!")
    else:
        print(f"\nML found baseline is already optimal for this maze.")
    
    print("\nBaseline path:")
    print_path_compact(baseline_path)
    
    print("\nML-predicted optimal path:")
    print_path_compact(best_path)
    
def print_path_compact(path):
    directions = []
    for i in range(1, len(path)):
        dx = path[i][0] - path[i-1][0]
        dy = path[i][1] - path[i-1][1]
        
        if dx == 1: directions.append('R')
        elif dx == -1: directions.append('L')
        elif dy == -1: directions.append('U')
        elif dy == 1: directions.append('D')
    
    # Group consecutive directions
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
    
    print("  " + " ".join(grouped))
    print(f"  Total: {len(path)-1} steps")


if __name__ == "__main__":
    main()

