import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Načtení a čištění dat (stejné jako v regresi)
df = pd.read_csv('dataset.csv')
cols_to_clean = ['study_hours', 'sleep_hours', 'attendance', 'previous_score', 'coffee_cups', 'final_score']
for col in cols_to_clean:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

# Úloha 3: Vytvoření klasifikační proměnné
df['passed'] = (df['final_score'] >= 75).astype(int)

# Úloha 4: Explorace - rozdíly mezi skupinami
print("Průměrné hodnoty podle toho, zda student prošel:\n", df.groupby('passed').mean())

# Úloha 5: Model (Logistická regrese)
X = df[['study_hours', 'sleep_hours', 'attendance']]
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# Úloha 6: Vyhodnocení
y_pred = model.predict(X_test)
print(f"\nÚspěšnost modelu (Accuracy): {accuracy_score(y_test, y_pred) * 100:.2f} %")

# Úloha 7: Pravděpodobnost
proba = model.predict_proba(X_test)
print("\nPravděpodobnost (Neprojde / Projde) pro testovací data:\n", proba)

# Úloha 8: Interpretace
print("\nKoeficienty logistické regrese (vliv na šanci projít):")
for feature, coef in zip(X.columns, model.coef_[0]):
    print(f"{feature}: {coef:.2f}")
