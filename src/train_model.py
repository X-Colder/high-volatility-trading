"""
Train machine learning model for volatility breakout prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import joblib
import warnings

warnings.filterwarnings("ignore")


class ModelTrainer:
    def __init__(self, model_type: str = "random_forest", random_state: int = 42):
        """
        Args:
            model_type: 'random_forest', 'xgboost', 'logistic', 'gradient_boosting'
            random_state: Random seed
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None

    def prepare_data(
        self,
        df: pd.DataFrame,
        feature_cols: list = None,
        target_col: str = "target_binary",
    ):
        """
        Prepare features and target for training.

        Returns:
            X (features), y (target)
        """
        if feature_cols is None:
            # Default feature columns
            feature_cols = [
                "atr",
                "bb_width",
                "returns_std",
                "hist_volatility",
                "hl_range",
                "hl_range_sma",
                "rsi",
                "macd",
                "macd_hist",
                "sma_cross",
                "volume_ratio",
                "roc",
            ]

        # Filter available columns
        available_cols = [col for col in feature_cols if col in df.columns]
        self.feature_columns = available_cols

        X = df[available_cols].copy()
        y = df[target_col].copy()

        # Handle NaN
        X = X.fillna(method="ffill").fillna(0)
        y = y.fillna(0)

        return X, y

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
    ):
        """Train model."""
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Initialize model
        if self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=-1,
            )
        elif self.model_type == "xgboost":
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1,
            )
        elif self.model_type == "logistic":
            self.model = LogisticRegression(
                random_state=self.random_state, max_iter=1000
            )
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=100, max_depth=5, random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Train
        self.model.fit(X_train_scaled, y_train)

        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_pred = self.model.predict(X_val_scaled)
            y_pred_proba = self.model.predict_proba(X_val_scaled)[:, 1]

            print("Validation Results:")
            print(f"Accuracy: {accuracy_score(y_val, y_pred):.4f}")
            print(f"ROC AUC: {roc_auc_score(y_val, y_pred_proba):.4f}")
            print("\nClassification Report:")
            print(classification_report(y_val, y_pred))

        return self.model

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def save_model(self, path: str):
        """Save model and scaler."""
        if self.model is None:
            raise ValueError("No model to save.")

        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "feature_columns": self.feature_columns,
                "model_type": self.model_type,
            },
            path,
        )
        print(f"Model saved to {path}")

    def load_model(self, path: str):
        """Load model and scaler."""
        saved = joblib.load(path)
        self.model = saved["model"]
        self.scaler = saved["scaler"]
        self.feature_columns = saved["feature_columns"]
        self.model_type = saved["model_type"]
        print(f"Model loaded from {path}")

        return self


def train_volatility_model(
    df: pd.DataFrame, model_type: str = "random_forest", test_size: float = 0.2
) -> ModelTrainer:
    """
    Complete training pipeline.

    Returns:
        Trained ModelTrainer instance
    """
    # Prepare data
    trainer = ModelTrainer(model_type=model_type)
    X, y = trainer.prepare_data(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, shuffle=False
    )

    # Train
    trainer.train(X_train, y_train, X_test, y_test)

    return trainer


if __name__ == "__main__":
    # Example usage
    import yfinance as yf
    from feature_engineer import FeatureEngineer

    # Fetch data
    print("Fetching data...")
    ticker = yf.Ticker("AAPL")
    df = ticker.history(start="2020-01-01", end="2023-12-31", interval="1d")
    df.columns = [col.lower() for col in df.columns]
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))

    # Generate features with target
    print("Generating features...")
    fe = FeatureEngineer(lookback_window=20)
    df_feat = fe.generate_features(df, add_target=True)

    # Train model
    print("Training model...")
    trainer = train_volatility_model(df_feat, model_type="random_forest")

    # Save model
    trainer.save_model("../models/volatility_model.pkl")

    # Make predictions on new data
    print("\nMaking predictions on latest data...")
    latest_data = df_feat.tail(100)
    X_latest, _ = trainer.prepare_data(latest_data)
    predictions = trainer.predict(X_latest)
    probabilities = trainer.predict_proba(X_latest)[:, 1]

    latest_data["prediction"] = predictions
    latest_data["probability"] = probabilities

    print("Predictions summary:")
    print(f"Long signals: {(predictions == 1).sum()}")
    print(f"Short signals: {(predictions == 0).sum()}")
    print("\nLatest predictions:")
    print(latest_data[["close", "atr", "rsi", "prediction", "probability"]].tail(10))
