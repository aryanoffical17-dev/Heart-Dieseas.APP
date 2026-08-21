
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

df = pd.read_csv("../../../../../OneDrive/Desktop/CSV File/heart.csv")


cholesterol_mean = df.loc[
    df["Cholesterol"] != 0,
    "Cholesterol"
].mean()

resting_bp_mean = df.loc[
    df["RestingBP"] != 0,
    "RestingBP"
].mean()

df["Cholesterol"] = df["Cholesterol"].replace(
    0,
    cholesterol_mean
)

df["RestingBP"] = df["RestingBP"].replace(
    0,
    resting_bp_mean
)

df_encode = pd.get_dummies(
    df,
    drop_first=True
)

df_encode = df_encode.astype(int)

X = df_encode.drop(
    "HeartDisease",
    axis=1
)

y = df_encode["HeartDisease"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier()

model.fit(
    X_train_scaled,
    y_train
)

y_pred = model.predict(
    X_test_scaled
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

print("Accuracy:", round(accuracy, 4))
print("F1 Score:", round(f1, 4))

print(
    classification_report(
        y_test,
        y_pred
    )
)

joblib.dump(
    model,
    "KNN_Heart.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "columns.pkl"
)

print("KNN_Heart.pkl created")
print("scaler.pkl created")
print("columns.pkl created")