import joblib
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

df = sns.load_dataset("titanic")
features = ["pclass", "sex", "age", "fare"]
df = df[features + ["survived"]].dropna()
df["sex"] = df["sex"].map({"female": 1, "male": 0})

X = df[features]
y = df["survived"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "model.joblib")
print("Success! model.joblib file created.")