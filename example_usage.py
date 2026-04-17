import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from daml import DAMLRegressor, DriftDetector, evaluate_and_adapt, DAMLTuner

def main():
    print("========================================")
    print(" DAML: Production ML System Evaluation  ")
    print("========================================\n")
    
    print("Generating Synthetic Data (Simulating a real-world messy dataset)...")
    X, y = make_regression(n_samples=1000, n_features=20, noise=0.5, random_state=42)
    # Introducing artificial missing values for preprocessing test
    X[np.random.randint(0, 1000, 50), np.random.randint(0, 20, 50)] = np.nan
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\n[1] --- AutoML: Hyperparameter Tuning ---")
    param_distributions = {
        'n_models': [3, 5, 7],
        'lambda_param': [0.5, 1.0, 1.5]
    }
    base_model = DAMLRegressor(random_state=42)
    tuner = DAMLTuner(model=base_model, param_distributions=param_distributions, n_iter=4, cv=2)
    
    best_model = tuner.fit(X_train, y_train)

    print("\n[2] --- Standard Prediction & Uncertainty Output ---")
    # Deploy model with prediction and uncertainty estimation
    out = best_model.predict(X_test, return_uncertainty=True)
    preds = out["prediction"]
    uncertainty = out["uncertainty"]
    confidence = out["confidence_score"]
    
    mse = mean_squared_error(y_test, preds)
    print(f"Test MSE: {mse:.4f}")
    print(f"Sample Prediction: {preds[0]:.2f}")
    print(f"Sample Uncertainty: {uncertainty[0]:.2f} (Confidence: {confidence[0]:.2%})")

    print("\n[3] --- Explainability (Feature Importances) ---")
    importances = best_model.feature_importances_
    # Top 3 features
    top_indices = np.argsort(importances)[::-1][:3]
    for idx in top_indices:
        print(f"Feature {idx}: {importances[idx]:.4f} relative importance")

    print("\n[4] --- Serialization (Save/Load) ---")
    filepath = "daml_model.pkl"
    best_model.save_model(filepath)
    loaded_model = DAMLRegressor.load_model(filepath)

    print("\n[5] --- Advanced Continuous Drift Handling (KS-Test) ---")
    detector = DriftDetector(window_size=200, p_value_threshold=0.01)
    detector.fit(X_train)

    print("Simulating Feature Drift over time...")
    X_drifted = X_test + 2.5  # Massive distribution shift
    y_drifted = y_test + 15.0
    
    # Assess and handle concept drift robustly
    loaded_model, X_drift_test, y_drift_test = evaluate_and_adapt(loaded_model, detector, X_drifted, y_drifted)

    # Retest model on the drifted test data 
    new_out = loaded_model.predict(X_drift_test, return_uncertainty=True)
    new_mse = mean_squared_error(y_drift_test, new_out["prediction"])
    print(f"\nFinal Drift-Adapted Test MSE: {new_mse:.4f}")

if __name__ == "__main__":
    main()
