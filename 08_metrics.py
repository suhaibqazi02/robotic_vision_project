import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# ML Algorithms
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import silhouette_score

# Paths
ROOT_DIR = Path(__file__).parent.resolve()
REPORTS_DIR = ROOT_DIR / "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

def generate_synthetic_robotic_data():
    """Generates synthetic sensor data for a mobile robot."""
    np.random.seed(42)
    n_samples = 1000
    
    # Features: Proximity Sensor 1, Proximity Sensor 2, Battery Level, Speed
    X = np.random.rand(n_samples, 4)
    
    # Classification Labels: 0 (Stop), 1 (Move Forward), 2 (Turn)
    y_class = np.zeros(n_samples, dtype=int)
    y_class[X[:, 0] < 0.2] = 2  # Close to obstacle on left -> Turn
    y_class[X[:, 1] < 0.2] = 2  # Close to obstacle on right -> Turn
    y_class[(X[:, 0] >= 0.2) & (X[:, 1] >= 0.2)] = 1  # Clear path -> Forward
    y_class[X[:, 2] < 0.1] = 0  # Battery low -> Stop
    
    # Regression Target: Distance to nearest wall (derived from sensors)
    y_reg = (X[:, 0] + X[:, 1]) / 2 + np.random.normal(0, 0.05, n_samples)
    
    return X, y_class, y_reg

class QLearningSimulation:
    """A simple Q-Learning simulation for robotic navigation in a 5x5 grid."""
    def __init__(self, size=5):
        self.size = size
        self.q_table = np.zeros((size * size, 4))  # 4 actions: Up, Down, Left, Right
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1
        
    def run(self, episodes=500):
        rewards_history = []
        for _ in range(episodes):
            state = 0  # Start at top-left
            total_reward = 0
            steps = 0
            while state != self.size**2 - 1 and steps < 50:
                if np.random.rand() < self.epsilon:
                    action = np.random.randint(4)
                else:
                    action = np.argmax(self.q_table[state])
                
                # Simple grid movement logic
                new_state = state
                if action == 0 and state >= self.size: new_state -= self.size # Up
                if action == 1 and state < self.size*(self.size-1): new_state += self.size # Down
                if action == 2 and state % self.size != 0: new_state -= 1 # Left
                if action == 3 and (state + 1) % self.size != 0: new_state += 1 # Right
                
                reward = 10 if new_state == self.size**2 - 1 else -1
                
                # Q-Update
                old_value = self.q_table[state, action]
                next_max = np.max(self.q_table[new_state])
                self.q_table[state, action] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
                
                state = new_state
                total_reward += reward
                steps += 1
            rewards_history.append(total_reward)
        return rewards_history

def run_academic_comparisons():
    print("Generating synthetic robotic sensor data...")
    X, y_c, y_r = generate_synthetic_robotic_data()
    X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_c, test_size=0.2)
    _, _, y_r_train, y_r_test = train_test_split(X, y_r, test_size=0.2)

    results = {"timestamp": datetime.now().isoformat()}

    # 1. Classification
    print("Evaluating Classification Algorithms (KNN, SVM, Decision Tree)...")
    models = {
        "KNN": KNeighborsClassifier(n_neighbors=3),
        "SVM": SVC(probability=True),
        "DecisionTree": DecisionTreeClassifier()
    }
    
    # 2. Ensemble Learning (Voting)
    ensemble = VotingClassifier(estimators=[(n, m) for n, m in models.items()], voting='soft')
    models["Ensemble_Voting"] = ensemble

    class_metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_c_train)
        preds = model.predict(X_test)
        class_metrics[name] = {
            "accuracy": accuracy_score(y_c_test, preds),
            "precision": precision_score(y_c_test, preds, average='weighted'),
            "recall": recall_score(y_c_test, preds, average='weighted'),
            "f1": f1_score(y_c_test, preds, average='weighted')
        }
    results["classification"] = class_metrics

    # 3. Regression
    print("Evaluating Regression (Linear Regression)...")
    reg = LinearRegression()
    reg.fit(X_train, y_r_train)
    r_preds = reg.predict(X_test)
    results["regression"] = {
        "rmse": np.sqrt(mean_squared_error(y_r_test, r_preds)),
        "mae": mean_absolute_error(y_r_test, r_preds),
        "r2": r2_score(y_r_test, r_preds)
    }

    # 4. Clustering
    print("Evaluating Clustering (K-Means)...")
    kmeans = KMeans(n_clusters=3, n_init=10)
    clusters = kmeans.fit_predict(X)
    results["clustering"] = {
        "silhouette": silhouette_score(X, clusters)
    }

    # 5. Reinforcement Learning
    print("Running Q-Learning Simulation...")
    rl = QLearningSimulation()
    rl_history = rl.run()
    results["q_learning"] = {
        "final_avg_reward": np.mean(rl_history[-50:]),
        "convergence_episode": 500
    }

    # Save to JSON
    output_path = REPORTS_DIR / "assignment_metrics.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSuccess: Metrics saved to {output_path}")

    # --- Plotting ---
    print("Generating visualization graphs...")
    
    # Classification Comparison Plot
    df_class = pd.DataFrame(class_metrics).T
    df_class.plot(kind='bar', figsize=(10, 6))
    plt.title("Classification Algorithm Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "classification_comparison.png")
    
    # RL Convergence Plot
    plt.figure(figsize=(10, 5))
    plt.plot(pd.Series(rl_history).rolling(window=20).mean())
    plt.title("Q-Learning Convergence Analysis (Moving Average Reward)")
    plt.xlabel("Episode")
    plt.ylabel("Cumulative Reward")
    plt.grid(True)
    plt.savefig(REPORTS_DIR / "q_learning_convergence.png")

    print(f"Graphs generated in {REPORTS_DIR}")

if __name__ == "__main__":
    run_academic_comparisons()
