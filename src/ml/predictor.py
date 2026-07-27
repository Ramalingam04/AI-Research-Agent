import os
import pickle
import numpy as np
import tensorflow as tf

class DocumentClassifier:
    def __init__(self, model_path="./models/tf_classifier.keras", cat_path="./models/categories.pickle"):
        self.model = None
        self.categories = []
        
        # Load the saved model if it exists
        if os.path.exists(model_path) and os.path.exists(cat_path):
            self.model = tf.keras.models.load_model(model_path)
            with open(cat_path, "rb") as f:
                self.categories = pickle.load(f)

    def predict(self, text_sample: str) -> str:
        if not self.model or not self.categories or not text_sample.strip():
            return "Uncategorized"
        
        # Ask the AI to guess the category
        predictions = self.model.predict([text_sample], verbose=0)
        class_idx = np.argmax(predictions[0])
        return self.categories[class_idx]