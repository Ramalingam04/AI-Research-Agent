import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

CATEGORIES = [
    "Artificial Intelligence",
    "Machine Learning",
    "Computer Vision",
    "Natural Language Processing",
    "Robotics",
    "Cyber Security",
    "Cloud Computing"
]

def train_model():
    os.makedirs("./models", exist_ok=True)
    
    # We explicitly wrap the text in a NumPy array to prevent Windows crashes
    sample_texts = np.array([
        "neural networks deep learning reinforcement learning agents gpt transformer",
        "supervised learning linear regression gradient descent classification clustering",
        "image segmentation object detection convolutional neural network vision opencv",
        "llm prompt engineering tokenization named entity recognition syntax",
        "kinematics actuators autonomous navigation ros lidars manipulators control",
        "firewall encryption vulnerability zero trust threat detection malware pen testing",
        "kubernetes docker aws microservices serverless cloud infrastructure terraform"
    ])
    labels = np.array([0, 1, 2, 3, 4, 5, 6])

    vectorizer = layers.TextVectorization(max_tokens=1000, output_mode="int", output_sequence_length=50)
    vectorizer.adapt(sample_texts)

    model = models.Sequential([
        vectorizer,
        layers.Embedding(1000, 16, mask_zero=True),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(CATEGORIES), activation="softmax")
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    # Convert data directly to TensorFlow Tensors for maximum stability
    X_train = tf.convert_to_tensor(sample_texts)
    y_train = tf.convert_to_tensor(labels)

    # Train the model
    model.fit(X_train, y_train, epochs=15, verbose=0)
    
    # Save the files
    model.save("./models/tf_classifier.keras")
    with open("./models/categories.pickle", "wb") as f:
        pickle.dump(CATEGORIES, f)
        
    print("TensorFlow Model successfully trained and saved!")

if __name__ == "__main__":
    train_model()