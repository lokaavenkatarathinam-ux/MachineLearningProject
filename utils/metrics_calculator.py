import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

class MetricsCalculator:
    @staticmethod
    def plot_confusion_matrix(cm, ax):
        """Plot confusion matrix"""
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted Labels')
        ax.set_ylabel('True Labels')
        ax.set_title('Confusion Matrix')
    
    @staticmethod
    def plot_feature_importance(model, n_features, ax):
        """Plot feature importance"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            ax.bar(range(n_features), importances[indices])
            ax.set_xlabel('Feature Index')
            ax.set_ylabel('Importance')
            ax.set_title('Feature Importance')
    
    @staticmethod
    def plot_regression_results(y_true, y_pred, ax):
        """Plot regression results"""
        ax.scatter(y_true, y_pred, alpha=0.5)
        ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'k--', lw=2)
        ax.set_xlabel('Actual Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title('Actual vs Predicted')
    
    @staticmethod
    def plot_clusters(X, labels, ax):
        """Plot cluster results"""
        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.7)
        ax.set_xlabel('Feature 1')
        ax.set_ylabel('Feature 2')
        ax.set_title('Cluster Visualization')
        plt.colorbar(scatter, ax=ax)