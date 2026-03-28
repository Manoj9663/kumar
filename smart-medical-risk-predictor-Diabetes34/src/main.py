from .logger import setup_logger
from pathlib import Path

logger = setup_logger()
# ---------- RESULTS FOLDER SETUP ----------
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

def run_notebook_pipeline():
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        import warnings
        warnings.filterwarnings('ignore')
        
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.metrics import (accuracy_score, confusion_matrix,
                                    classification_report, ConfusionMatrixDisplay)
        
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, Input
        from tensorflow.keras.callbacks import EarlyStopping
        
        print("All libraries imported successfully!")
        
        # --- Cell Separator ---
        
        # ── CELL 2: Load Dataset ─────────────────────────────────────
        # Using the same dataset columns seen in your notebook
        # Replace 'diabetes_dataset.csv' with your actual file path
        import pandas as pd
        df = pd.read_csv('C:\\Jupyter\\diabetes.csv')
        print("Shape:", df.shape)
        print("\nFirst 5 rows:")
        df.head()
        
        # --- Cell Separator ---
        
        # ── CELL 3: Data Exploration ─────────────────────────────────
        print("Dataset Info:")
        print(df.info())
        print("\nBasic Statistics:")
        print(df.describe())
        print("\nMissing Values:")
        print(df.isnull().sum())
        print("\nTarget Distribution:")
        print(df['diabetes'].value_counts())
        
        # --- Cell Separator ---
        
        
        # ── CELL 4: Data Preprocessing ───────────────────────────────
        # Clean column names
        df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
        
        # Drop ID column if exists
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
        
        # Encode categorical columns
        le = LabelEncoder()
        if 'gender' in df.columns:
            df['gender'] = le.fit_transform(df['gender'])          # Male=1, Female=0
        
        if 'physical_activity' in df.columns:
            activity_map = {'Low': 0, 'Medium': 1, 'High': 2}
            df['physical_activity'] = df['physical_activity'].map(activity_map)
        
        # Replace zeros with column mean for medical columns
        # (zeros are medically impossible for these features)
        medical_cols = ['glucose', 'blood_pressure', 'bmi', 'cholesterol', 'insulin']
        for col in medical_cols:
            if col in df.columns:
                mean_val = df[col][df[col] != 0].mean()
                df[col] = df[col].replace(0, mean_val)
        
        print("After preprocessing:")
        print(df.isnull().sum())
        print("\nData types:")
        print(df.dtypes)
        
        # --- Cell Separator ---
        
        # ── CELL 5: Outlier Handling (IQR Method) ────────────────────
        cols_to_clip = [c for c in df.columns if c != 'diabetes']
        
        for col in cols_to_clip:
            if df[col].dtype in ['float64', 'int64']:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                df[col] = np.clip(df[col], lower, upper)
        
        print("Outliers handled using IQR method.")
        
        # --- Cell Separator ---
        
        # ── CELL 6: Visualization ────────────────────────────────────
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle('Feature Distributions by Diabetes Status', fontsize=16, fontweight='bold')
        
        plot_cols = ['glucose', 'bmi', 'age', 'blood_pressure', 'cholesterol', 'insulin']
        plot_cols = [c for c in plot_cols if c in df.columns]
        
        for i, col in enumerate(plot_cols[:6]):
            ax = axes[i // 3][i % 3]
            for label, color in zip([0, 1], ['steelblue', 'tomato']):
                subset = df[df['diabetes'] == label][col]
                ax.hist(subset, bins=30, alpha=0.6, color=color,
                        label='No Diabetes' if label == 0 else 'Diabetes')
            ax.set_title(col.replace('_', ' ').title())
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'feature_distributions.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Distribution plot saved.")
        
        # --- Cell Separator ---
        
        # ── CELL 7: Correlation Heatmap ──────────────────────────────
        plt.figure(figsize=(14, 10))
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=0.5)
        plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # --- Cell Separator ---
        
        # ── CELL 8: Feature Selection & Splitting ────────────────────
        X = df.drop('diabetes', axis=1)
        y = df['diabetes']
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        print(f"Training samples : {X_train.shape[0]}")
        print(f"Testing  samples : {X_test.shape[0]}")
        print(f"Features         : {X.shape[1]}")
        
        # --- Cell Separator ---
        
        # ── CELL 9: Logistic Regression ──────────────────────────────
        print("=" * 50)
        print("  MODEL 1: LOGISTIC REGRESSION")
        print("=" * 50)
        
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        
        lr_acc = accuracy_score(y_test, lr_pred)
        print(f"\nAccuracy: {lr_acc:.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, lr_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, lr_pred))
        
        # Plot confusion matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, lr_pred, ax=ax,
            display_labels=['No Diabetes', 'Diabetes'],
            cmap='Blues')
        ax.set_title('Logistic Regression - Confusion Matrix')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'lr_confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        
        # --- Cell Separator ---
        
        #  ── CELL 10: SVM ─────────────────────────────────────────────
        # print("=" * 50)
        # print("  MODEL 2: SUPPORT VECTOR MACHINE (SVM)")
        # print("=" * 50)
        
        svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
        svm_model.fit(X_train, y_train)
        svm_pred = svm_model.predict(X_test)
        
        svm_acc = accuracy_score(y_test, svm_pred)
        print(f"\nAccuracy: {svm_acc:.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, svm_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, svm_pred))
        
        # Plot confusion matrix
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, svm_pred, ax=ax,
            display_labels=['No Diabetes', 'Diabetes'],
            cmap='Oranges')
        ax.set_title('SVM - Confusion Matrix')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'svm_confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        
        # --- Cell Separator ---
        
        # ── CELL 11: Deep Neural Network (DNN) ───────────────────────
        print("=" * 50)
        print("  MODEL 3: DEEP NEURAL NETWORK (DNN)")
        print("=" * 50)
        
        dnn = Sequential([
            Input(shape=(X_train.shape[1],)),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        dnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        dnn.summary()
        
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        history = dnn.fit(
            X_train, y_train,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=1
        )
        
        # Evaluate DNN
        dnn_loss, dnn_acc = dnn.evaluate(X_test, y_test, verbose=0)
        dnn_pred = (dnn.predict(X_test) > 0.5).astype(int).flatten()
        
        print(f"\nDNN Test Accuracy : {dnn_acc:.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, dnn_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, dnn_pred))
        
        # Plot training history
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[0].set_title('DNN Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].legend()
        
        axes[1].plot(history.history['loss'], label='Train Loss')
        axes[1].plot(history.history['val_loss'], label='Val Loss')
        axes[1].set_title('DNN Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'dnn_training_history.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # --- Cell Separator ---
        
        # ── CELL 12: Feature Importance ──────────────────────────────
        print("=" * 50)
        print("  KEY CONTRIBUTING FEATURES")
        print("=" * 50)
        
        # Use Logistic Regression coefficients as feature importance
        feature_names = X.columns.tolist()
        importance = np.abs(lr_model.coef_[0])
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        print(importance_df.to_string(index=False))
        
        # Plot
        plt.figure(figsize=(10, 6))
        colors = ['#e74c3c' if i < 3 else '#3498db' for i in range(len(importance_df))]
        plt.barh(importance_df['Feature'][::-1], importance_df['Importance'][::-1], color=colors[::-1])
        plt.xlabel('Importance (|Coefficient|)')
        plt.title('Key Contributing Features to Diabetes Prediction', fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # --- Cell Separator ---
        
        # ── CELL 13: Risk Categorization System ──────────────────────
        def get_risk_level(probability):
            """Classify risk level based on predicted probability."""
            if probability >= 0.70:
                return "High"
            elif probability >= 0.40:
                return "Medium"
            else:
                return "Low"
        
        def recommendation(risk):
            """Return health recommendation based on risk level."""
            if risk == "High":
                return ("⚠️  Consult a doctor immediately. "
                        "Monitor blood sugar daily. Strict diet control required.")
            elif risk == "Medium":
                return ("🔶 Exercise regularly and control your diet. "
                        "Schedule a medical check-up within 3 months.")
            else:
                return ("✅ Maintain a healthy lifestyle. "
                        "Regular exercise, balanced diet, annual check-up recommended.")
        
        # Test the recommendation system
        for risk in ["High", "Medium", "Low"]:
            print(f"Risk: {risk:6s} → {recommendation(risk)}")
        
        # --- Cell Separator ---
        
        # ── CELL 14: Full Prediction Pipeline ────────────────────────
        def predict_diabetes(input_data: dict):
            """
            Full prediction pipeline.
            input_data: dict with feature names as keys.
            Returns prediction, risk level, probability, recommendation.
            """
            input_df = pd.DataFrame([input_data])
        
            # Ensure same columns as training (handle missing cols)
            for col in X.columns:
                if col not in input_df.columns:
                    input_df[col] = 0
        
            input_df = input_df[X.columns]
            input_scaled = scaler.transform(input_df)
        
            # DNN probability
            prob = float(dnn.predict(input_scaled, verbose=0)[0][0])
            prediction = 1 if prob >= 0.5 else 0
            risk = get_risk_level(prob)
        
            # Top 3 contributing features (from LR)
            top_features = importance_df['Feature'].head(3).tolist()
        
            print("=" * 55)
            print("         DIABETES RISK PREDICTION REPORT")
            print("=" * 55)
            print(f"  Prediction Probability : {prob:.2%}")
            print(f"  Diagnosis              : {'DIABETIC' if prediction == 1 else 'NOT DIABETIC'}")
            print(f"  Risk Level             : {risk}")
            print(f"  Key Contributing       : {', '.join(top_features)}")
            print(f"  Recommendation         : {recommendation(risk)}")
            print("=" * 55)
        
            return {
                'prediction': prediction,
                'probability': prob,
                'risk_level': risk,
                'recommendation': recommendation(risk),
                'top_features': top_features
            }
        
        # ── Example usage ──
        # Replace values below with a real patient's data
        sample_patient = {
            'age': 55,
            'gender': 1,           # 1=Male, 0=Female
            'bmi': 30.5,
            'glucose': 160,
            'blood_pressure': 85,
            'cholesterol': 220,
            'heart_rate': 80,
            'sleep_hours': 6.0,
            'physical_activity': 0,  # 0=Low
            'smoking': 1,
            'alcohol_intake': 1,
            'family_history': 1,
            'stress_level': 3,
            'diet_score': 4,
            'steps_per_day': 3000,
            'work_hours': 9,
            'water_intake_ltr': 1.5,
            'insulin': 100
        }
        
        result = predict_diabetes(sample_patient)
        
        
        
        # --- Cell Separator ---
        
        # ── CELL 15: Model Comparison Summary ────────────────────────
        print("\n" + "=" * 50)
        print("        MODEL PERFORMANCE SUMMARY")
        print("=" * 50)
        print(f"  Logistic Regression : {lr_acc:.4f} ({lr_acc*100:.1f}%)")
        print(f"  SVM (RBF kernel)    : {svm_acc:.4f} ({svm_acc*100:.1f}%)")
        print(f"  Deep Neural Network : {dnn_acc:.4f} ({dnn_acc*100:.1f}%)")
        print("=" * 50)
        
        # Bar chart comparison
        models = ['Logistic\nRegression', 'SVM', 'DNN']
        scores = [lr_acc, svm_acc, dnn_acc]
        colors = ['#3498db', '#e67e22', '#2ecc71']
        
        plt.figure(figsize=(8, 5))
        bars = plt.bar(models, scores, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
        plt.ylim(0, 1.0)
        plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.4, label='Baseline (50%)')
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{score:.2%}', ha='center', va='bottom', fontweight='bold')
        plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("\n✅ Project Complete! All requirements satisfied.")
        logger.info("Pipeline executed successfully.")
    except Exception as e:
        logger.error(f"Error during execution: {e}")
        raise