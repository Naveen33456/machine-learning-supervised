import joblib, os, sys # type: ignore
from sklearn.svm import SVC# type: ignore
from sklearn.ensemble import RandomForestClassifier# type: ignore
from sklearn.neighbors import KNeighborsClassifier# type: ignore
from sklearn.metrics import accuracy_score# type: ignore
from utils.feature_extractor import extract_features

train_path = r"C:\Users\Naveen\OneDrive\Documents\MLDemoVSCode\Dataset\Training_set\Training_set"
test_path  = r"C:\Users\Naveen\OneDrive\Documents\MLDemoVSCode\Dataset\test\test"


def main():
    print("Extracting features...")
    try:
        X_train, y_train = extract_features(train_path)
        X_test, y_test   = extract_features(test_path)
    except Exception as e:
        print("Feature extraction failed:", e)
        sys.exit(1)

    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        print("Error: No training or test data found. Check dataset paths and images.")
        sys.exit(1)

    models = {
        "SVM": SVC(kernel="linear", probability=True),
        "RandomForest": RandomForestClassifier(n_estimators=100),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }

    best_model = None
    best_accuracy = 0

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"{name} Accuracy: {acc}")

        joblib.dump(model, f"models/{name}.pkl")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            joblib.dump(best_model, "models/best_model.pkl")

    print("\nBest Model Saved!")


if __name__ == "__main__":
    main()