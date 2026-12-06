import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import config
from logger import logger

def load_processed_data():
    """Load processed features and target values."""
    try:
        df = pd.read_csv(config.PROCESSED_DATA_PATH)

        X = df[config.FEATURES]
        y = df[config.TARGET]

        return X, y

    except FileNotFoundError:
        raise FileNotFoundError("Processed dataset not found.")

    except pd.errors.EmptyDataError:
        raise ValueError("The processed dataset is empty.")

    except KeyError:
        raise ValueError("Required dataset columns are missing.")

def split_data(X, y):
    """Split the dataset into training and testing sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test

def train_models(X_train, y_train):
    """Train Linear Regression and Random Forest models."""
    linear_model = LinearRegression()

    forest_model = RandomForestRegressor(
        n_estimators=config.N_ESTIMATORS,
        random_state=config.RANDOM_STATE
    )

    linear_model.fit(X_train, y_train)
    forest_model.fit(X_train, y_train)

    print("Linear Regression trained successfully.")
    print("Random Forest trained successfully.")
    logger.info("Both AI models trained successfully.")
    return linear_model, forest_model

def compare_models(linear_model, forest_model, X_train, y_train):
    """Select the best model using cross-validation MAE."""
    models = {
        "Linear Regression": linear_model,
        "Random Forest": forest_model
    }

    results = {}

    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train,
            cv=config.CV_FOLDS,
            scoring="neg_mean_absolute_error"
        )

        mae = -scores.mean()
        results[name] = mae

        print(f"{name} - Validation MAE: {mae:.2f}")

    best_name = min(results, key=results.get)

    print("\nBest model:", best_name)
    logger.info(f"Selected model: {best_name}")
    return models[best_name]

def evaluate_model(model, X_test, y_test):
    """Evaluate the selected model on testing data."""
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n===== Final Model Evaluation =====")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.4f}")

def predict_grade(model, studytime, failures, absences, G1, G2):
    """Predict the final grade for a student."""
    student = pd.DataFrame({
        "studytime": [studytime],
        "failures": [failures],
        "absences": [absences],
        "G1": [G1],
        "G2": [G2]
    })

    prediction = model.predict(student)[0]

    return round(float(prediction), 2)

def save_model(model):
    """Save the trained model for future predictions."""
    joblib.dump(model, config.MODEL_PATH)

    logger.info("Trained model saved successfully.")

    print("\nModel saved successfully.")

if __name__ == "__main__":
    X, y = load_processed_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    linear_model, forest_model = train_models(
        X_train, y_train
    )

    best_model = compare_models(
        linear_model, forest_model, X_train, y_train
    )

    evaluate_model(best_model, X_test, y_test)

    predicted_grade = predict_grade(
        best_model, 2, 0, 4, 14, 16
    )

    print("\n===== Student Grade Prediction =====")
    print("Predicted final grade:", predicted_grade, "/ 20")

    save_model(best_model)