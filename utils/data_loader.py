from sklearn.datasets import load_iris, load_diabetes, load_wine, load_breast_cancer, make_blobs
import pandas as pd
import numpy as np

class DataLoader:
    @staticmethod
    def load_dataset(dataset_id):
        """Load dataset by ID"""
        datasets = {
            'iris': (load_iris, 'classification'),
            'diabetes': (load_diabetes, 'regression'),
            'wine': (load_wine, 'classification'),
            'breast_cancer': (load_breast_cancer, 'classification'),
            'blobs': (lambda: (make_blobs(n_samples=300, centers=3, n_features=2, random_state=42)), 'clustering')
        }
        
        if dataset_id not in datasets:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        loader_func, problem_type = datasets[dataset_id]
        data = loader_func()
        
        if dataset_id == 'blobs':
            X, y = data
        else:
            X, y = data.data, data.target
        
        return X, y, problem_type
    
    @staticmethod
    def load_custom_dataset(file_path):
        """Load custom dataset from file"""
        # Implementation for custom file uploads
        pass