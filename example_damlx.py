import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from daml import DAMLX

def main():
    print("==================================================")
    print(" DAML-X: Self-Evolving & Reinforcement-Learned ML ")
    print("==================================================\n")
    
    # 1. Generate Synthetic Streaming Data
    print("Initializing cold-start baseline data...")
    X, y = make_regression(n_samples=500, n_features=10, random_state=42)
    X_train, X_stream, y_train, y_stream = train_test_split(X, y, test_size=0.8, random_state=42)

    # 2. Initialize DAML-X Intelligent System
    print("\n--- Bootstrapping DAML-X Evolution Engine ---")
    # memory_capacity=5000: Temporal memory for storing recurring drifts
    model = DAMLX(n_jobs=-1, rl_epsilon=0.1, memory_capacity=5000)
    model.fit(X_train, y_train)

    print(f"Base ensemble initialized with {len(model.models_)} models.")
    
    # 3. Stream Data (Simulating Real-World Time Series)
    print("\n--- Commencing Continuous Stream Ingestion ---")
    batch_size = 50
    
    for i in range(0, len(X_stream), batch_size):
        X_batch = X_stream[i:i+batch_size]
        y_batch = y_stream[i:i+batch_size]
        
        # Introduce anomalous drift periodically to trigger the RL agent
        if i == 150:
            print("\n[!] Injecting MASSIVE Structural Concept Drift...")
            X_batch += 5.0
            y_batch += 20.0
            
        elif i == 300:
            print("\n[!] Injecting Subdued Statistical Drift...")
            X_batch *= 1.5

        # Evaluate current pre-update accuracy
        preds = model.predict(X_batch)
        from sklearn.metrics import mean_squared_error
        pre_error = mean_squared_error(y_batch, preds)
        
        # Execute intelligent, meta-controlled autonomous update
        model.stream_update(X_batch, y_batch)
        
        print(f"Batch {i//batch_size + 1} Processed | Base Error: {pre_error:.2f} | Current Ensemble Size: {len(model.models_)}")

    print("\n--- DAML-X End Pipeline Summary ---")
    print("Episodic Memories Stored (Drift Patterns):", len(model.memory.state_history))
    print("Learned f_theta Weights [Disagreement, Uncertainty, Drift]:", np.round(model.meta_controller.learned_weights, 3))
    print("Final Model Count:", len(model.models_))

if __name__ == "__main__":
    main()
