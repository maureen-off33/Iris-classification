import joblib
import numpy as np

model = joblib.load("models/best_model.pkl")

sample = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = model.predict(sample)

print("Predicted Species:", prediction[0])