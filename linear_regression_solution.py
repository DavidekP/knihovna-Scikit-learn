import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Úloha 1: Načtení dat
df = pd.read_csv('dataset.csv')
print("Prvních 5 řádků:\n", df.head())
print("\nZákladní info:")
df.info()

# Úloha 2: Čištění dat
# Převod sloupců na čísla. Co nelze převést (např. '?', 'invalid'), stane se NaN
cols_to_clean = ['study_hours', 'sleep_hours', 'attendance', 'previous_score', 'coffee_cups', 'final_score']
for col in cols_to_clean:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Nahrazení chybějících hodnot (NaN) mediánem daného sloupce
for col in cols_to_clean:
    df[col] = df[col].fillna(df[col].median())

print("\nData po vyčištění:\n", df)

# Úloha 6: Korelace
print("\nKorelace s výsledkem:\n", df.corr()['final_score'].sort_values(ascending=False))

# Úloha 7: Model (Lineární regrese)
X = df[['study_hours', 'sleep_hours', 'attendance', 'coffee_cups']] # Vstupy
y = df['final_score'] # Výstup

# Rozdělení na trénovací a testovací sadu (pro reálné vyhodnocení)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train) # Trénování
y_pred = model.predict(X_test) # Predikce

# Úloha 8: Interpretace
print("\nKoeficienty modelu:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.2f}")

print(f"\nPřesnost modelu (R2 skóre): {r2_score(y_test, y_pred):.2f}")
