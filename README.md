# Analýza výkonu studentů a predikční modely

Tento projekt obsahuje analýzu dat o studentech a dva modely strojového učení (Lineární a Logistická regrese), které pomáhají predikovat jejich akademický výkon.

## Postup čištění dat (Úloha 2)
Surová data obsahovala několik problémů: chybějící hodnoty (prázdné buňky, `NaN`), textové nesmysly v číselných sloupcích (`?`, `invalid`).
* **Krok 1:** Všechny analyzované sloupce jsem pomocí `pd.to_numeric(errors='coerce')` převedl na čísla. Vadné texty se tím změnily na hodnotu `NaN` (Not a Number).
* **Krok 2:** Všechny chybějící hodnoty `NaN` jsem nahradil mediánem daného sloupce. Medián je odolnější vůči extrémním výkyvům než obyčejný průměr.

## A. Lineární regrese (Predikce bodů)

* **Úloha 1 (Problematické sloupce):** Problematické byly sloupce `study_hours`, `attendance`, `previous_score` a `final_score`, kde chyběly hodnoty nebo obsahovaly znaky typu `?`.
* **Úloha 3 & 4 (Vztahy a docházka):** Z korelační matice vyplývá, že docházka (`attendance`) a počet hodin učení (`study_hours`) mají silný pozitivní vliv na `final_score`. Vztah se zdá být do jisté míry lineární – čím více hodin a vyšší docházka, tím lepší výsledek.
* **Úloha 5 (Vliv kávy):** Z dat vyplývá negativní korelace mezi kávou a výsledkem. To neznamená, že káva zhoršuje výkon, ale spíše naznačuje, že studenti s velkým množstvím káv málo spí (`sleep_hours`), což vede k horším výsledkům.
* **Úloha 6 (Korelace):** Nejvíce s výsledkem překvapivě koreluje předchozí výsledek (`previous_score`) a docházka (`attendance`).
* **Úloha 8 (Interpretace modelu):** Koeficienty ukázaly, že největší váhu na finální skóre má docházka a hodiny studia. Dává to smysl – reprezentuje to konzistentní snahu studenta.

## B. Logistická regrese (Projde / Neprojde)

* **Úloha 3 (Proč nepředpovídáme číslo?):** Škola potřebuje jasné rozhodnutí. Často nepotřebujeme vědět, zda bude mít student 76 nebo 81 bodů, zajímá nás pouze, zda splní limit pro postup. Klasifikace nám rovnou odpoví na binární otázku Ano/Ne.
* **Úloha 4 (Rozdíly mezi skupinami):** Studenti, kteří prošli, měli v průměru výrazně vyšší docházku a více hodin studia, zatímco spotřeba kávy byla u nich nižší.
* **Úloha 7 (Pravděpodobnost):** Výstup `.predict_proba()` dává pravděpodobnost. Pokud je hodnota 0.8 pro třídu 1, znamená to, že model si je na 80 % jistý, že student projde. Hranici (threshold) necháváme typicky na 50 % (0.5), ale můžeme ji upravit podle přísnosti.
* **Úloha 8 (Co zvyšuje šanci):** Kladné koeficienty u `study_hours` a `attendance` zvyšují šanci na úspěch. Naopak nižší spánek šanci sráží dolů.
* **Úloha 9 (Využití v praxi):** Pokud pravděpodobnost úspěchu studenta klesne pod 60 % (threshold = 0.6), automatický systém by mohl vygenerovat varovný e-mail studentovi a jeho tutorovi s nabídkou doučování, aby se problém zachytil včas před zkouškou.

## C. Vlastní analýza (Úloha 10)
**Otázka:** Mají studenti s extrémním množstvím vypité kávy (> 3 šálky) a nízkým spánkem (< 7 hodin) horší průměrné skóre než zbytek třídy?
**Řešení v pandas:**
`extreme_students = df[(df['coffee_cups'] > 3) & (df['sleep_hours'] < 7)]`
`print(extreme_students['final_score'].mean())`
Výsledek ukazuje, že tito přetažení studenti dosahují hluboko podprůměrných výsledků.
