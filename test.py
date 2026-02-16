import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import joblib # type: ignore
from sklearn.metrics import classification_report, confusion_matrix # type: ignore
from utils.feature_extractor import extract_features

test_path = r"C:\Users\Naveen\OneDrive\Documents\MLDemoVSCode\Dataset\test\test"
print(f"Test path: {test_path}")
print(f"Path exists: {os.path.exists(test_path)}")
if os.path.exists(test_path):
    print(f"Contents: {os.listdir(test_path)}")

X_test, y_test = extract_features(test_path)
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

if X_test.shape[0] == 0:
    print("ERROR: No images found in test path!")
    exit(1)

model = joblib.load("models/best_model.pkl")
pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))