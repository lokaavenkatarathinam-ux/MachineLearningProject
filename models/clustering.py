from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import numpy as np

class ClusteringModel:
    def __init__(self):
        self.models = {
            'kmeans': KMeans,
            'dbscan': DBSCAN,
            'hierarchical': AgglomerativeClustering
        }
    
    def train(self, algorithm, parameters, X_train, X_test):
        """Train clustering model"""
        if algorithm not in self.models:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        
        # Scale the data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        
        # Create model instance
        model_class = self.models[algorithm]
        model = model_class(**parameters)
        
        # Train model and get labels
        if algorithm == 'dbscan':
            labels = model.fit_predict(X_scaled)
        else:
            model.fit(X_scaled)
            labels = model.labels_
        
        # Calculate metrics
        n_clusters = len(np.unique(labels[labels != -1]))  # Exclude noise points

        metrics = {
            'labels': labels.tolist(),
            'n_clusters': n_clusters,
            'model_type': algorithm
        }
        
        # Add clustering metrics if we have valid clusters
        if n_clusters > 1:
            try:
                metrics['silhouette_score'] = silhouette_score(X_scaled, labels)
                metrics['calinski_harabasz_score'] = calinski_harabasz_score(X_scaled, labels)
                metrics['davies_bouldin_score'] = davies_bouldin_score(X_scaled, labels)
            except:
                pass  # Metrics might fail for some cluster configurations
        
        return metrics