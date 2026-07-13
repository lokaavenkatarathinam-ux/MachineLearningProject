from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import numpy as np

class DataPreprocessor:
    @staticmethod
    def preprocess(X, y=None, problem_type='classification'):
        """Deprecated: use fit_transform/transform to avoid data leakage"""
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        return X_scaled

    @staticmethod
    def fit_transform(X):
        """Fit imputer and scaler on training data and transform it.
        Returns (X_scaled, imputer, scaler).
        """
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        return X_scaled, imputer, scaler

    @staticmethod
    def transform(X, imputer, scaler):
        """Apply previously fitted imputer and scaler to new data"""
        X_imputed = imputer.transform(X)
        X_scaled = scaler.transform(X_imputed)
        return X_scaled

    @staticmethod
    def encode_labels(y):
        """Encode categorical labels"""
        le = LabelEncoder()
        return le.fit_transform(y)
