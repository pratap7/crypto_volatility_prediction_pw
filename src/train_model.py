import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

from data_preprocessing import load_and_preprocess
from feature_engineering import add_features, create_target

def main():
    # Load, preprocess, engineer
    df = load_and_preprocess('crypto_data.csv')
    df = add_features(df)
    df = create_target(df, forward_days=5)
    
    # Select features and target
    feature_cols = ['vol_20d', 'parkinson_20d', 'atr_14d', 'bb_width', 
                    'liq_ratio', 'vol_change', 'spread', 'return']
    X = df[feature_cols].copy()
    y = df['target_vol']
    valid = X.notna().all(axis=1) & y.notna()
    df = df.loc[valid].copy()
    X, y = X.loc[valid], y.loc[valid]
    
    # Time-based split (e.g., date cut)
    # Assume df has 'Date' column
    train_mask = df['Date'] < pd.Timestamp('2022-01-01')
    test_mask = df['Date'] >= pd.Timestamp('2022-01-01')
    
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Test RMSE: {rmse:.4f} (annualized volatility points)")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test R²: {r2:.4f}")
    
    # Feature importance
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nFeature importance:\n", importances)
    
    # Save model and scaler
    joblib.dump(model, 'volatility_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')

if __name__ == "__main__":
    main()