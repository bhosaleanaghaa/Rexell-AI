# scripts/train_all_models.py

import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib


class ModelTrainer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.best_model_name = None
        self.best_model = None

    def load_and_split_data(self, test_size=0.2, random_state=42):
        df = pd.read_csv(self.data_path)

        X = df.drop(columns=['scalping_label'])
        y = df['scalping_label']

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        return self

    def train_lightgbm(self):
        print("🚀 Training LightGBM model...")

        self.model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=-1,
            random_state=42,
            class_weight='balanced'
        )

        self.model.fit(self.X_train, self.y_train)

        y_pred = self.model.predict(self.X_test)
        y_proba = self.model.predict_proba(self.X_test)[:, 1]

        print("\n📊 Model Evaluation:")
        print(classification_report(self.y_test, y_pred))
        print("ROC-AUC:", roc_auc_score(self.y_test, y_proba))

        self.best_model = self.model
        self.best_model_name = "LightGBM"

        return self

    def save_model(self, output_path):
        joblib.dump(self.best_model, output_path)
        print(f"✅ Model saved at {output_path}")
        return self
