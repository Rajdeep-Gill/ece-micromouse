import numpy as np
import heapq
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional


class PathSimulator:
    def __init__(self):
        self.max_velocity = 3
        self.acceleration = 1
        self.turn_time_penalty = 0.5

        # Time cost per velocity level
        self.time_costs = {
            0: 1.0,  # Stopped/starting
            1: 0.7,  # Slow
            2: 0.4,  # Medium
            3: 0.2,  # Fast
        }

    def simulate(self, path: List[Tuple[int, int]], walls=None) -> Dict:
        if len(path) < 2:
            return {"total_time": 0, "num_turns": 0, "avg_velocity": 0}

        total_time = 0
        num_turns = 0
        velocity = 0
        prev_direction = None
        velocities = [0]

        for i in range(1, len(path)):
            # Get current direction
            current_direction = self._get_direction(path[i - 1], path[i])

            # Check for turn
            if prev_direction is not None and current_direction != prev_direction:
                num_turns += 1
                velocity = 0  # Reset on turn
                total_time += self.turn_time_penalty

            # Calculate time based on current velocity
            total_time += self.time_costs[velocity]

            # Accelerate for next step
            velocity = min(velocity + self.acceleration, self.max_velocity)
            velocities.append(velocity)

            prev_direction = current_direction

        return {
            "total_time": total_time,
            "num_turns": num_turns,
            "avg_velocity": np.mean(velocities),
            "max_velocity_reached": max(velocities),
            "velocities": velocities,
        }

    def _get_direction(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Get direction code: 0=right, 1=up, 2=left, 3=down"""
        dx = pos2[0] - pos1[0]
        dy = pos2[1] - pos1[1]

        if dx == 1 and dy == 0:
            return 0  # right
        if dx == 0 and dy == -1:
            return 1  # up
        if dx == -1 and dy == 0:
            return 2  # left
        if dx == 0 and dy == 1:
            return 3  # down

        return -1  # Invalid


class PathFeatureExtractor:
    """Extract features from paths that predict performance"""

    def __init__(self):
        self.simulator = PathSimulator()

    def extract_features(self, path: List[Tuple[int, int]]) -> Dict:
        """Extract comprehensive features from a path"""

        if len(path) < 2:
            return self._empty_features()

        features = {}

        # Basic metrics
        features["path_length"] = len(path) - 1  # Number of moves

        # Direction analysis
        directions = self._get_path_directions(path)
        features["num_turns"] = self._count_turns(directions)
        features["turn_rate"] = features["num_turns"] / max(features["path_length"], 1)

        # Straight section analysis
        straight_sections = self._get_straight_sections(directions)
        if straight_sections:
            features["num_straight_sections"] = len(straight_sections)
            features["avg_straight_length"] = np.mean(straight_sections)
            features["max_straight_length"] = max(straight_sections)
            features["min_straight_length"] = min(straight_sections)
            features["std_straight_length"] = np.std(straight_sections)
            features["total_straight_distance"] = sum(straight_sections)
        else:
            features["num_straight_sections"] = 0
            features["avg_straight_length"] = 0
            features["max_straight_length"] = 0
            features["min_straight_length"] = 0
            features["std_straight_length"] = 0
            features["total_straight_distance"] = 0

        sim_results = self.simulator.simulate(path)
        features["simulated_time"] = sim_results["total_time"]
        features["simulated_avg_velocity"] = sim_results["avg_velocity"]
        features["simulated_max_velocity"] = sim_results["max_velocity_reached"]

        features["straightness_score"] = self._calculate_straightness(path)
        features["path_efficiency"] = self._calculate_efficiency(path)
        features["max_consecutive_turns"] = self._max_consecutive_turns(directions)
        features["turn_clustering_score"] = self._turn_clustering(directions)

        features["high_velocity_distance"] = self._high_velocity_potential(
            straight_sections
        )
        features["acceleration_opportunities"] = sum(
            1 for s in straight_sections if s >= 3
        )

        return features

    def _get_path_directions(self, path: List[Tuple[int, int]]) -> List[int]:
        """Get list of direction codes for path"""
        directions = []
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]

            if dx == 1 and dy == 0:
                directions.append(0)  # right
            elif dx == 0 and dy == -1:
                directions.append(1)  # up
            elif dx == -1 and dy == 0:
                directions.append(2)  # left
            elif dx == 0 and dy == 1:
                directions.append(3)  # down

        return directions

    def _count_turns(self, directions: List[int]) -> int:
        """Count direction changes"""
        if len(directions) < 2:
            return 0
        return sum(
            1 for i in range(1, len(directions)) if directions[i] != directions[i - 1]
        )

    def _get_straight_sections(self, directions: List[int]) -> List[int]:
        """Get lengths of all straight sections"""
        if not directions:
            return []

        sections = []
        current_length = 1

        for i in range(1, len(directions)):
            if directions[i] == directions[i - 1]:
                current_length += 1
            else:
                sections.append(current_length)
                current_length = 1
        sections.append(current_length)

        return sections

    def _calculate_straightness(self, path: List[Tuple[int, int]]) -> float:
        """Calculate how straight the path is (0-1, higher is straighter)"""
        if len(path) < 2:
            return 1.0

        # Manhattan distance vs actual path length
        start, end = path[0], path[-1]
        manhattan = abs(end[0] - start[0]) + abs(end[1] - start[1])
        actual_length = len(path) - 1

        return manhattan / max(actual_length, 1)

    def _calculate_efficiency(self, path: List[Tuple[int, int]]) -> float:
        return self._calculate_straightness(path)

    def _max_consecutive_turns(self, directions: List[int]) -> int:
        """Maximum number of consecutive turns"""
        if len(directions) < 2:
            return 0

        max_consecutive = 0
        current_consecutive = 0

        for i in range(1, len(directions)):
            if directions[i] != directions[i - 1]:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0

        return max_consecutive

    def _turn_clustering(self, directions: List[int]) -> float:
        """Measure how clustered turns are (lower is better)"""
        if len(directions) < 2:
            return 0.0

        turn_positions = [
            i for i in range(1, len(directions)) if directions[i] != directions[i - 1]
        ]

        if len(turn_positions) < 2:
            return 0.0

        # Calculate variance of turn spacing
        spacings = [
            turn_positions[i + 1] - turn_positions[i]
            for i in range(len(turn_positions) - 1)
        ]

        return np.std(spacings) if spacings else 0.0

    def _high_velocity_potential(self, straight_sections: List[int]) -> int:
        """Total distance where max velocity (3) can be achieved"""
        # Need at least 3 moves in same direction to reach max velocity
        return sum(max(0, s - 2) for s in straight_sections)

    def _empty_features(self) -> Dict:
        """Return empty feature dict"""
        return {
            key: 0.0
            for key in [
                "path_length",
                "num_turns",
                "turn_rate",
                "num_straight_sections",
                "avg_straight_length",
                "max_straight_length",
                "min_straight_length",
                "std_straight_length",
                "total_straight_distance",
                "simulated_time",
                "simulated_avg_velocity",
                "simulated_max_velocity",
                "straightness_score",
                "path_efficiency",
                "max_consecutive_turns",
                "turn_clustering_score",
                "high_velocity_distance",
                "acceleration_opportunities",
            ]
        }


class PathGenerator:
    """Generate diverse paths through a maze"""

    def __init__(self, maze_walls, size=8):
        self.size = size
        self.maze_walls = self._build_walls_dict(maze_walls, size)

    def _build_walls_dict(self, maze_wall_list, size):
        """Convert list-based maze configuration to dictionary format"""
        walls = {}
        for row in range(size):
            for col in range(size):
                walls[(col, row)] = {
                    "right": False,
                    "up": False,
                    "left": False,
                    "down": False,
                }

        for row in range(size):
            walls[(0, row)]["left"] = True
            walls[(size - 1, row)]["right"] = True
        for col in range(size):
            walls[(col, 0)]["up"] = True
            walls[(col, size - 1)]["down"] = True

        if maze_wall_list:
            for wall_def in maze_wall_list:
                if len(wall_def) == 2:
                    first, second = wall_def
                    if isinstance(second, str):
                        pos, direction = first, second
                        walls[pos][direction] = True
                        opposite = {
                            "right": "left",
                            "left": "right",
                            "up": "down",
                            "down": "up",
                        }
                        dx, dy = 0, 0
                        if direction == "right":
                            dx = 1
                        elif direction == "left":
                            dx = -1
                        elif direction == "up":
                            dy = -1
                        elif direction == "down":
                            dy = 1
                        adjacent_pos = (pos[0] + dx, pos[1] + dy)
                        if adjacent_pos in walls:
                            walls[adjacent_pos][opposite[direction]] = True
                    else:
                        x1, y1 = first
                        x2, y2 = second
                        if x2 == x1 + 1 and y2 == y1:
                            walls[(x1, y1)]["right"] = True
                            walls[(x2, y2)]["left"] = True
                        elif x2 == x1 - 1 and y2 == y1:
                            walls[(x1, y1)]["left"] = True
                            walls[(x2, y2)]["right"] = True
                        elif y2 == y1 + 1 and x2 == x1:
                            walls[(x1, y1)]["down"] = True
                            walls[(x2, y2)]["up"] = True
                        elif y2 == y1 - 1 and x2 == x1:
                            walls[(x1, y1)]["up"] = True
                            walls[(x2, y2)]["down"] = True

        return walls

    def dijkstra_shortest_path(
        self, start: Tuple[int, int], goal: List[Tuple[int, int]]
    ) -> Optional[List[Tuple[int, int]]]:
        """Find shortest path using Dijkstra's algorithm"""

        pq = [(0, start, [start])]
        visited = set()

        while pq:
            cost, pos, path = heapq.heappop(pq)

            if pos in visited:
                continue

            visited.add(pos)

            if pos in goal:
                return path

            for next_pos in self._get_neighbors(pos):
                if next_pos not in visited:
                    heapq.heappush(pq, (cost + 1, next_pos, path + [next_pos]))

        return None

    def generate_all_paths(
        self,
        start: Tuple[int, int],
        goal: List[Tuple[int, int]],
        max_length: Optional[int] = None,
    ) -> List[List[Tuple[int, int]]]:
        """Generate ALL possible paths from start to goal using DFS.

        Args:
            start: Starting position
            goal: List of goal positions
            max_length: Optional maximum path length to prevent infinite loops (defaults to size^2 * 2)

        Returns:
            List of all unique paths from start to any goal position
        """
        if max_length is None:
            max_length = self.size * self.size * 2  # Reasonable upper bound

        all_paths = []
        goal_set = set(goal)

        def dfs(current: Tuple[int, int], path: List[Tuple[int, int]], visited: set):
            """Recursively find all paths using depth-first search"""

            # Check if we reached a goal
            if current in goal_set:
                all_paths.append(path.copy())
                return  # Found a complete path, stop exploring from here

            # Check if path is too long (prevent infinite exploration)
            if len(path) >= max_length:
                return

            # Explore all neighbors
            for neighbor in self._get_neighbors(current):
                if neighbor not in visited:
                    # Add neighbor to path and visited set
                    path.append(neighbor)
                    visited.add(neighbor)

                    # Recurse
                    dfs(neighbor, path, visited)

                    # Backtrack
                    path.pop()
                    visited.remove(neighbor)

        # Start DFS from the starting position
        initial_visited = {start}
        dfs(start, [start], initial_visited)

        print(f"Found {len(all_paths)} unique paths from {start} to goal")

        return all_paths

    def _get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get valid neighboring positions (no walls)"""
        x, y = pos
        neighbors = []

        # Check each direction
        directions = {
            "right": (x + 1, y, "right"),
            "up": (x, y - 1, "up"),
            "left": (x - 1, y, "left"),
            "down": (x, y + 1, "down"),
        }

        for new_x, new_y, direction in directions.values():
            # Check bounds
            if 0 <= new_x < self.size and 0 <= new_y < self.size:
                # Check walls
                if not self.maze_walls.get(pos, {}).get(direction, False):
                    neighbors.append((new_x, new_y))

        return neighbors


class TrainingDataGenerator:
    def __init__(self):
        self.feature_extractor = PathFeatureExtractor()
        self.simulator = PathSimulator()

    def generate_from_maze(
        self,
        maze_walls: Dict,
        size: int,
        start: Tuple[int, int],
        goal: List[Tuple[int, int]],
        max_path_length: Optional[int] = None,
    ) -> pd.DataFrame:
        print(f"Generating ALL possible paths for maze...")

        generator = PathGenerator(maze_walls, size)

        # Generate ALL paths
        paths = generator.generate_all_paths(start, goal, max_length=max_path_length)

        print(f"Generated {len(paths)} valid paths")

        # Get baseline (shortest path)
        baseline_path = generator.dijkstra_shortest_path(start, goal)
        baseline_time = self.simulator.simulate(baseline_path)["total_time"]

        print(f"Baseline time: {baseline_time:.2f}")

        # Extract features and labels
        data = []
        for path in paths:
            # Features
            features = self.feature_extractor.extract_features(path)

            # Actual performance
            sim_result = self.simulator.simulate(path)
            actual_time = sim_result["total_time"]

            # Labels
            is_faster = actual_time < baseline_time
            time_improvement = baseline_time - actual_time

            record = {
                **features,
                "actual_time": actual_time,
                "baseline_time": baseline_time,
                "is_faster_than_baseline": is_faster,
                "time_improvement": time_improvement,
                "relative_performance": actual_time / baseline_time,
            }

            data.append(record)

        df = pd.DataFrame(data)

        print(
            f"Faster than baseline: {df['is_faster_than_baseline'].sum()} / {len(df)}"
        )
        print(
            f"Best time: {df['actual_time'].min():.2f} (improvement: {df['time_improvement'].max():.2f})"
        )

        return df



class PathPerformancePredictor:
    def __init__(self):
        self.time_predictor = None
        self.faster_classifier = None
        self.feature_names = None

    def train(self, training_data: pd.DataFrame):
        feature_cols = [
            col
            for col in training_data.columns
            if col
            not in [
                "actual_time",
                "baseline_time",
                "is_faster_than_baseline",
                "time_improvement",
                "relative_performance",
            ]
        ]

        X = training_data[feature_cols]
        y_time = training_data["actual_time"]
        y_faster = training_data["is_faster_than_baseline"]

        self.feature_names = feature_cols

        X_train, X_test, y_time_train, y_time_test, y_faster_train, y_faster_test = (
            train_test_split(X, y_time, y_faster, test_size=0.2, random_state=42)
        )

        print("\nTraining prediction model...")
        self.time_predictor = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.time_predictor.fit(X_train, y_time_train)

        # Evaluate
        y_pred_time = self.time_predictor.predict(X_test)
        mae = mean_absolute_error(y_time_test, y_pred_time)
        r2 = r2_score(y_time_test, y_pred_time)

        print(f"  MAE: {mae:.3f} time units")
        print(f"  R²: {r2:.3f}")

        # Train faster/slower classifier
        print("\nTraining faster/slower classifier...")
        self.faster_classifier = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.faster_classifier.fit(X_train, y_faster_train)

        # Evaluate
        y_pred_faster = self.faster_classifier.predict(X_test)
        accuracy = (y_pred_faster == y_faster_test).mean()

        print(f"  Accuracy: {accuracy:.3f}")

        # Feature importance
        self._print_feature_importance()

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)

    def _print_feature_importance(self):
        """Print top feature importances"""
        print("\nTop 10 Most Important Features:")
        print("-" * 60)

        importances = self.time_predictor.feature_importances_
        indices = np.argsort(importances)[::-1][:10]

        for i, idx in enumerate(indices, 1):
            print(f"  {i}. {self.feature_names[idx]:30s}: {importances[idx]:.4f}")

    def predict_time(self, features: Dict) -> float:
        """Predict time for a path given its features"""
        X = pd.DataFrame([features])[self.feature_names]
        return self.time_predictor.predict(X)[0]

    def predict_faster(self, features: Dict) -> bool:
        """Predict if path is faster than baseline"""
        X = pd.DataFrame([features])[self.feature_names]
        return self.faster_classifier.predict(X)[0]

    def save(self, filepath: str):
        """Save trained model"""
        model_data = {
            "time_predictor": self.time_predictor,
            "faster_classifier": self.faster_classifier,
            "feature_names": self.feature_names,
        }
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")

    def load(self, filepath: str):
        """Load trained model"""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)

        self.time_predictor = model_data["time_predictor"]
        self.faster_classifier = model_data["faster_classifier"]
        self.feature_names = model_data["feature_names"]
        print(f"Model loaded from {filepath}")


def find_optimal_path_with_ml(
    maze_walls: Dict,
    size: int,
    start: Tuple[int, int],
    goal: List[Tuple[int, int]],
    model: PathPerformancePredictor,
    max_path_length: Optional[int] = None,
) -> Tuple[List[Tuple], float]:
    """Find optimal path using ML model by evaluating ALL possible paths.

    Args:
        maze_walls: Maze wall configuration
        size: Size of the maze
        start: Starting position
        goal: List of goal positions
        model: Trained ML model for path prediction
        max_path_length: Optional maximum path length (defaults to size^2 * 2)

    Returns:
        Tuple of (best_path, predicted_time)
    """

    # Generate ALL candidate paths
    generator = PathGenerator(maze_walls, size)
    extractor = PathFeatureExtractor()
    simulator = PathSimulator()

    paths = generator.generate_all_paths(start, goal, max_length=max_path_length)
    print(f"Generated {len(paths)} valid paths")

    # Get baseline
    baseline_path = generator.dijkstra_shortest_path(start, goal)
    baseline_time = simulator.simulate(baseline_path)["total_time"]
    print(f"Baseline (shortest path) time: {baseline_time:.2f}")

    best_path = None
    best_predicted_time = float("inf")

    path_evaluations = []

    for path in paths:
        features = extractor.extract_features(path)
        predicted_time = model.predict_time(features)
        is_faster = model.predict_faster(features)
        actual_time = simulator.simulate(path)["total_time"]

        path_evaluations.append(
            {
                "path": path,
                "predicted_time": predicted_time,
                "actual_time": actual_time,
                "is_faster_predicted": is_faster,
                "is_faster_actual": actual_time < baseline_time,
            }
        )

        if predicted_time < best_predicted_time:
            best_predicted_time = predicted_time
            best_path = path

    actual_best = min(path_evaluations, key=lambda x: x["actual_time"])

    print(f"\nML Model Selection:")
    print(f"  Predicted best time: {best_predicted_time:.2f}")
    print(
        f"  Actual time of ML choice: {simulator.simulate(best_path)['total_time']:.2f}"
    )

    print(f"\nActual Best Path:")
    print(f"  Time: {actual_best['actual_time']:.2f}")

    print(f"\nComparison:")
    ml_actual = simulator.simulate(best_path)["total_time"]
    if ml_actual == actual_best["actual_time"]:
        print(f"  [SUCCESS] ML found the actual best path!")
    else:
        error = ml_actual - actual_best["actual_time"]
        print(f"  [WARNING] ML choice is {error:.2f} time units suboptimal")

    improvement = baseline_time - ml_actual
    print(
        f"\nImprovement over baseline: {improvement:.2f} time units ({improvement/baseline_time*100:.1f}%)"
    )

    return best_path, best_predicted_time


if __name__ == "__main__":
    print("Path Feature Learning System - Ready to use!")
    print("\nExample usage:")
    print("1. Generate training data from multiple mazes")
    print("2. Train ML model")
    print("3. Apply to new mazes")
