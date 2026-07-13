import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'ml-showcase-capstone-2024'
    DEBUG = True
    UPLOAD_FOLDER = 'data/uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

    @staticmethod
    def init_app(app):
        # Create necessary directories
        if not os.path.exists(Config.UPLOAD_FOLDER):
            os.makedirs(Config.UPLOAD_FOLDER)