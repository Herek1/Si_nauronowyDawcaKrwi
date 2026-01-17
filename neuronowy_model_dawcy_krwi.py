import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

import joblib

sns.set(style="whitegrid")

#prep data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"
df = pd.read_csv(url)
df.columns = ['Recency', 'Frequency', 'Monetary', 'Time', 'Target']

print(df.shape)

X = df[['Recency','Frequency','Monetary','Time']].values
y = df['Target'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2025, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#wykresy
plt.figure(figsize=(5,4))
sns.countplot(x=y)
plt.title("Rozkład klas")
plt.show()

plt.figure(figsize=(7,5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Macierz korelacji")
plt.show()

#model
models = {
    "LogReg": LogisticRegression(),
    "RF": RandomForestClassifier(n_estimators=100, random_state=2025),
    "MLP": MLPClassifier(hidden_layer_sizes=(8,), max_iter=500, random_state=2025)
}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()

    print(f"{name}: test={acc:.4f}, cv={cv:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Nie", "Tak"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix – {name}")
    plt.show()

neurons = [2, 4, 8, 16, 32, 64]
train_acc, test_acc = [], []

for n in neurons:
    mlp_tmp = MLPClassifier(hidden_layer_sizes=(n,), max_iter=800, random_state=2025)
    mlp_tmp.fit(X_train, y_train)
    train_acc.append(mlp_tmp.score(X_train, y_train))
    test_acc.append(mlp_tmp.score(X_test, y_test))

plt.plot(neurons, train_acc, marker="o", label="Train")
plt.plot(neurons, test_acc, marker="s", label="Test")
plt.xscale("log")
plt.xlabel("Liczba neuronów")
plt.ylabel("Accuracy")
plt.legend()
plt.title("MLP: liczba neuronów vs jakość")
plt.show()

#zapis
joblib.dump(models["LogReg"], "logreg_model.pkl")
joblib.dump(models["RF"], "rf_model.pkl")
joblib.dump(models["MLP"], "mlp_model.pkl")
joblib.dump(scaler, "scaler.pkl")

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

logreg = joblib.load("logreg_model.pkl")
rf = joblib.load("rf_model.pkl")
mlp = joblib.load("mlp_model.pkl")
scaler = joblib.load("scaler.pkl")

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data"
df = pd.read_csv(url)
df.columns = ['Recency', 'Frequency', 'Monetary', 'Time', 'Target']

X = df[['Recency','Frequency','Monetary','Time']].values
y = df['Target'].values

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=2025)
X_test = scaler.transform(X_test)


models = {'Logistic Regression': logreg,
          'Random Forest': rf,
          'MLP Classifier': mlp}

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Test Accuracy: {acc:.4f}")


# Predict new donor
# Recency - months since last donation (0 -> ~80)
# Frequency - total number of donations (1 -> ~50+)
# Monetary - total blood donated / proxy (250 -> 1250+)
# Time - months since first donation (0 -> ~100)
new_donor = [[2, 50, 1250, 30]]  # example features
new_donor_scaled = scaler.transform(new_donor)
prediction = mlp.predict(new_donor_scaled)
print("Will donate?" , "Yes" if prediction[0]==1 else "No")