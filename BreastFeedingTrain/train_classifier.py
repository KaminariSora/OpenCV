import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

FEATURES_CSV = "features.csv"
MODEL_OUT    = "model/posture_classifier.joblib"

FEATURE_NAMES = [
    "r_latch", "r_arm", "theta_elbow", "theta_latch", "theta_baby_tilt"
]


def main():
    df = pd.read_csv(FEATURES_CSV)
    print(f"จำนวนข้อมูลทั้งหมด: {len(df)} แถว")
    print(df.groupby(["split", "label"]).size())

    # ใช้ split เดิมที่มีอยู่จาก dataset/<class>/train|valid
    train_df = df[df["split"] == "train"]
    valid_df = df[df["split"] == "valid"]

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["label"]
    X_valid = valid_df[FEATURE_NAMES]
    y_valid = valid_df["label"]

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    # cross-validation บน training set เท่านั้น (ไม่แตะ valid)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
    print(f"\nCV accuracy (train only): {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    # ประเมินบน valid set จริง (เซตที่ roboflow แบ่งไว้)
    y_pred = pipeline.predict(X_valid)
    print("\n--- Valid set evaluation ---")
    print(classification_report(y_valid, y_pred,
          target_names=["incorrect", "correct"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_valid, y_pred))

    importances = pipeline.named_steps["clf"].feature_importances_
    print("\nFeature importance:")
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        print(f"  {name:<18}: {imp:.3f}")

    # เทรนรอบสุดท้ายด้วย train+valid รวมกัน เพื่อให้โมเดล production ใช้ข้อมูลครบ
    X_all = df[FEATURE_NAMES]
    y_all = df["label"]
    pipeline.fit(X_all, y_all)

    import os
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"\nบันทึกโมเดลแล้ว: {MODEL_OUT}")


if __name__ == "__main__":
    main()