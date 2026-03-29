import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def time_series_split(X, y, split_ratio=0.8):
    n = len(X)
    split_idx = int(n * split_ratio)

    X_train = X[:split_idx]
    X_test = X[split_idx:]

    y_train = y[:split_idx]
    y_test = y[split_idx:]

    return X_train, X_test, y_train, y_test

def build_features(time, physics_temp, heat_input_func):
    time = np.asarray(time)
    physics_temp = np.asarray(physics_temp)
    q = np.array([heat_input_func(t) for t in time])

    X = np.column_stack([time, physics_temp, q])
    return X

def train_residual_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

def evaluate_predictions(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"mae": mae, "rmse": rmse}