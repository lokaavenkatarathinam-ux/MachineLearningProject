from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

class RegressionModel:
    def __init__(self):
        self.models = {
            'linear_regression': LinearRegression,
            'ridge': Ridge,
            'lasso': Lasso,
            'decision_tree_reg': DecisionTreeRegressor,
            'random_forest_reg': RandomForestRegressor
        }
    
    def train(self, algorithm, parameters, X_train, X_test, y_train, y_test):
        """Train regression model"""
        if algorithm not in self.models:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        # Create model instance
        model_class = self.models[algorithm]
        model = model_class(**parameters)
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2_score': r2_score(y_test, y_pred),
            'predictions': y_pred.tolist(),
            'model_type': algorithm
        }
        
        # Return metrics and trained model for visualization
        return {**metrics, 'model': model}
