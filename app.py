from flask import Flask, render_template, request, jsonify, session
import pandas as pd
import numpy as np
import json
import io
import base64
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Import your own config
from config import Config

# Import custom modules
from models.classifier import ClassificationModel
from models.regression import RegressionModel
from models.clustering import ClusteringModel
from models.bayesian import BayesianModel
from utils.data_loader import DataLoader
from utils.preprocessing import DataPreprocessor
from utils.metrics_calculator import MetricsCalculator

app = Flask(__name__)
app.config.from_object(Config)

# Initialize models
classification_model = ClassificationModel()
regression_model = RegressionModel()
clustering_model = ClusteringModel()
bayesian_model = BayesianModel()
data_preprocessor = DataPreprocessor()
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/datasets', methods=['GET'])
def get_datasets():
    """Get available datasets"""
    datasets = [
        {'id': 'iris', 'name': 'Iris Dataset', 'type': 'classification'},
        {'id': 'diabetes', 'name': 'Diabetes Dataset', 'type': 'regression'},
        {'id': 'wine', 'name': 'Wine Dataset', 'type': 'classification'},
        {'id': 'breast_cancer', 'name': 'Breast Cancer Dataset', 'type': 'classification'},
        {'id': 'blobs', 'name': 'Synthetic Clusters', 'type': 'clustering'}
    ]
    return jsonify(datasets)

@app.route('/api/algorithms', methods=['GET'])
def get_algorithms():
    """Get algorithms by type"""
    algorithm_type = request.args.get('type', '')
    
    algorithms = {
        'classification': [
            {'id': 'logistic_regression', 'name': 'Logistic Regression'},
            {'id': 'decision_tree', 'name': 'Decision Tree'},
            {'id': 'random_forest', 'name': 'Random Forest'},
            {'id': 'knn', 'name': 'K-Nearest Neighbors'},
            {'id': 'svm', 'name': 'Support Vector Machine'}
        ],
        'regression': [
            {'id': 'linear_regression', 'name': 'Linear Regression'},
            {'id': 'ridge', 'name': 'Ridge Regression'},
            {'id': 'lasso', 'name': 'Lasso Regression'},
            {'id': 'decision_tree_reg', 'name': 'Decision Tree'},
            {'id': 'random_forest_reg', 'name': 'Random Forest'}
        ],
        'clustering': [
            {'id': 'kmeans', 'name': 'K-Means'},
            {'id': 'dbscan', 'name': 'DBSCAN'},
            {'id': 'hierarchical', 'name': 'Hierarchical'}
        ],
        'bayesian': [
            {'id': 'gaussian_nb', 'name': 'Gaussian Naive Bayes'},
            {'id': 'multinomial_nb', 'name': 'Multinomial Naive Bayes'}
        ]
    }
    
    return jsonify(algorithms.get(algorithm_type, []))

@app.route('/api/parameters', methods=['GET'])
def get_parameters():
    """Get parameters for specific algorithm"""
    algorithm = request.args.get('algorithm', '')
    
    parameters = {
        'logistic_regression': [
            {'name': 'C', 'type': 'number', 'default': 1.0, 'min': 0.1, 'max': 10.0, 'step': 0.1},
            {'name': 'max_iter', 'type': 'number', 'default': 100, 'min': 50, 'max': 1000, 'step': 50}
        ],
        'random_forest': [
            {'name': 'n_estimators', 'type': 'number', 'default': 100, 'min': 10, 'max': 500, 'step': 10},
            {'name': 'max_depth', 'type': 'number', 'default': 10, 'min': 1, 'max': 50, 'step': 1}
        ],
        'kmeans': [
            {'name': 'n_clusters', 'type': 'number', 'default': 3, 'min': 2, 'max': 10, 'step': 1}
        ],
        'knn': [
            {'name': 'n_neighbors', 'type': 'number', 'default': 5, 'min': 1, 'max': 20, 'step': 1}
        ]
    }
    
    return jsonify(parameters.get(algorithm, []))

@app.route('/api/train', methods=['POST'])
def train_model():
    """Train machine learning model"""
    try:
        data = request.get_json()
        algorithm = data['algorithm']
        parameters = data.get('parameters', {})
        dataset_id = data.get('dataset', 'iris')
        
        # Load dataset
        X, y, problem_type = DataLoader.load_dataset(dataset_id)

        # Split data (for supervised learning)
        if problem_type in ['classification', 'regression']:
            stratify = y if problem_type == 'classification' else None
            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=stratify
            )
            # Fit preprocessing on train only, then apply to test to avoid leakage
            X_train, imputer, scaler = DataPreprocessor.fit_transform(X_train_raw)
            X_test = DataPreprocessor.transform(X_test_raw, imputer, scaler)
        else:
            # For clustering, keep full data; preprocessing handled in model
            X_train, X_test, y_train, y_test = X, X, None, None

        # Train model based on algorithm type
        if problem_type == 'classification':
            results = classification_model.train(algorithm, parameters, X_train, X_test, y_train, y_test)
        elif problem_type == 'regression':
            results = regression_model.train(algorithm, parameters, X_train, X_test, y_train, y_test)
        elif problem_type == 'clustering':
            results = clustering_model.train(algorithm, parameters, X_train, X_test)
        else:
            return jsonify({'error': 'Unsupported problem type'})
        
        # Generate visualizations
        results['visualizations'] = generate_visualizations(
            results.get('model_type'), X_test, y_test, algorithm, problem_type, results
        )

        # Remove non-serializable objects like sklearn model instances
        if 'model' in results:
            results.pop('model', None)

        # Ensure all remaining values are JSON serializable (e.g., numpy types -> Python types)
        safe_results = make_json_safe(results)
        return jsonify(safe_results)

    except Exception as e:
        return jsonify({'error': str(e)})

def generate_visualizations(model_type, X_test, y_test, algorithm, problem_type, results):
    """Generate visualizations for results"""
    visualizations = {}

    try:
        plt.style.use('seaborn-v0_8')

        if problem_type == 'classification' and y_test is not None:
            # Confusion Matrix
            fig, ax = plt.subplots(figsize=(8, 6))
            MetricsCalculator.plot_confusion_matrix(results.get('confusion_matrix'), ax)
            visualizations['confusion_matrix'] = plot_to_base64(fig)

            # Feature Importance (for tree-based models)
            if model_type in ['random_forest', 'decision_tree']:
                trained_model = results.get('model')
                if trained_model is not None:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    MetricsCalculator.plot_feature_importance(trained_model, X_test.shape[1], ax)
                    visualizations['feature_importance'] = plot_to_base64(fig)

        elif problem_type == 'regression' and y_test is not None:
            # Prediction vs Actual
            fig, ax = plt.subplots(figsize=(8, 6))
            MetricsCalculator.plot_regression_results(y_test, results.get('predictions'), ax)
            visualizations['regression_plot'] = plot_to_base64(fig)

        elif problem_type == 'clustering':
            # Cluster visualization
            fig, ax = plt.subplots(figsize=(8, 6))
            MetricsCalculator.plot_clusters(X_test, results.get('labels'), ax)
            visualizations['cluster_plot'] = plot_to_base64(fig)

    except Exception as e:
        print(f"Visualization error: {e}")

    return visualizations

def make_json_safe(obj):
    """Recursively convert numpy/pandas and other non-serializable types to JSON-safe Python types"""
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Series):
        return obj.to_list()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, (bytes, bytearray)):
        try:
            return obj.decode('utf-8')
        except Exception:
            return base64.b64encode(bytes(obj)).decode('utf-8')
    item = getattr(obj, 'item', None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return obj if isinstance(obj, (str, int, float, bool)) or obj is None else str(obj)


def plot_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    plt.close(fig)
    return base64.b64encode(img.getvalue()).decode('utf-8')

if __name__ == '__main__':
    app.run(debug=True)
