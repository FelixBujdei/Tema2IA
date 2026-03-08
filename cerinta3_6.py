"""
Cerința 3.6 - Mini-analiză integrată pe dataset-ul Titanic
Autor: [Numele tău]
Data: [Data curentă]

Acest script realizează o analiză completă a ratei de supraviețuire
pe dataset-ul Titanic, folosind:
- Pandas pentru manipularea și agregarea datelor
- Seaborn pentru vizualizări statistice
- Matplotlib pentru personalizarea graficelor

Dataset-ul Titanic conține informații despre 891 de pasageri:
- age: vârsta
- sex: genul
- class: clasa biletului (First, Second, Third)
- fare: tariful plătit
- survived: dacă au supraviețuit (0 = nu, 1 = da)
- embark_town: portul de îmbarcare
- etc.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def incarca_si_exploreaza_datele() -> pd.DataFrame:
    """
    Încarcă dataset-ul Titanic și afișează informații generale.
    
    Returns:
        pd.DataFrame: DataFrame-ul cu datele Titanic
    """
    print("=== Încărcare dataset Titanic ===")
    print("-" * 50)
    
    # Încărcare dataset din seaborn
    titanic = sns.load_dataset('titanic')
    
    print(f"Dimensiune: {titanic.shape[0]} linii × {titanic.shape[1]} coloane")
    print(f"\nColoane disponibile: {titanic.columns.tolist()}")
    
    # Afișăm primele 3 înregistrări pentru a vedea structura
    print("\nPrimele 3 înregistrări:")
    print(titanic.head(3))
    
    return titanic

def analiza_valori_lipsa(titanic: pd.DataFrame):
    """
    Identifică și afișează coloanele cu valori lipsă.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    """
    print("\n=== Analiza valorilor lipsă ===")
    print("-" * 50)
    
    # Calculăm numărul de valori lipsă pentru fiecare coloană
    valori_lipsa = titanic.isnull().sum()
    
    # Filtrăm doar coloanele care au valori lipsă
    valori_lipsa = valori_lipsa[valori_lipsa > 0]
    
    if len(valori_lipsa) > 0:
        print("Coloane cu valori lipsă:")
        for col, val in valori_lipsa.items():
            procent = (val / len(titanic)) * 100
            print(f"  {col}: {val} valori lipsă ({procent:.1f}%)")
            
            # Explicații pentru valorile lipsă
            if col == 'age':
                print("    - Vârsta lipsește pentru mulți pasageri (probabil neînregistrată)")
            elif col == 'embarked':
                print("    - Portul de îmbarcare lipsește pentru 2 pasageri")
            elif col == 'embark_town':
                print("    - Același caz ca 'embarked', doar că în format string")
            elif col == 'deck':
                print("    - Puntea lipsește pentru majoritatea (doar prima clasă avea punte înregistrată)")
    else:
        print("Nu există valori lipsă în dataset.")
    
    # Rata globală de supraviețuire
    rata_globala = titanic['survived'].mean()
    print(f"\nRata globală de supraviețuire: {rata_globala:.1%}")

def analiza_supravietuire_sex(titanic: pd.DataFrame):
    """
    Analizează și afișează rata de supraviețuire în funcție de sex.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    """
    print("\n=== Rata de supraviețuire per sex ===")
    print("-" * 50)
    
    # Grupăm după sex și calculăm media supraviețuirii
    # observed=True pentru a evita warning-uri cu pandas
    rata_sex = titanic.groupby('sex', observed=True)['survived'].agg(['mean', 'count']).round(3)
    rata_sex['mean'] = rata_sex['mean'] * 100  # Convertim la procente
    
    for sex, row in rata_sex.iterrows():
        print(f"{sex.capitalize()}:")
        print(f"  - Număr pasageri: {int(row['count'])}")
        print(f"  - Rată supraviețuire: {row['mean']:.1f}%")
    
    # Calculăm diferența dintre sexe
    diferenta = abs(rata_sex.loc['female', 'mean'] - rata_sex.loc['male', 'mean'])
    print(f"\nDiferența dintre femei și bărbați: {diferenta:.1f}%")
    print("→ Femeile au avut o rată de supraviețuire semnificativ mai mare")

def analiza_supravietuire_clasa(titanic: pd.DataFrame):
    """
    Analizează și afișează rata de supraviețuire în funcție de clasă.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    """
    print("\n=== Rata de supraviețuire per clasă ===")
    print("-" * 50)
    
    # Grupăm după clasă și calculăm media supraviețuirii
    rata_clasa = titanic.groupby('class', observed=True)['survived'].agg(['mean', 'count']).round(3)
    rata_clasa['mean'] = rata_clasa['mean'] * 100  # Convertim la procente
    
    for clasa, row in rata_clasa.iterrows():
        print(f"Clasa {clasa}:")
        print(f"  - Număr pasageri: {int(row['count'])}")
        print(f"  - Rată supraviețuire: {row['mean']:.1f}%")
    
    # Calculăm diferența dintre clase
    diferenta = rata_clasa.loc['First', 'mean'] - rata_clasa.loc['Third', 'mean']
    print(f"\nDiferența dintre clasa I și clasa III: {diferenta:.1f}%")
    print("→ Pasagerii din clasa I au avut prioritate la bărcile de salvare")

def tabel_incrucisat_sex_si_clasa(titanic: pd.DataFrame):
    """
    Creează un tabel încrucișat cu rata de supraviețuire per sex și clasă.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    """
    print("\n=== Rata de supraviețuire per sex și clasă ===")
    print("-" * 50)
    
    # Creăm un tabel pivot
    # index = 'class' → rândurile sunt clasele
    # columns = 'sex' → coloanele sunt sexul
    # values = 'survived' → valorile sunt media supraviețuirii
    pivot = titanic.pivot_table(
        values='survived', 
        index='class',      # rânduri
        columns='sex',       # coloane
        aggfunc='mean',      # funcția de agregare = media
        observed=True
    ).round(3)
    
    # Convertim la procente pentru lizibilitate
    pivot_procente = pivot * 100
    
    print("Matricea ratei de supraviețuire (%):")
    print(pivot_procente)
    
    print("\nInterpretare:")
    print("- Femeile din clasa I: ~97% supraviețuire (aproape toate)")
    print("- Bărbații din clasa III: ~13% supraviețuire (foarte puțini)")
    print("- Diferența extremă arată inegalitățile sociale ale epocii")

def vizualizare_supravietuire(titanic: pd.DataFrame):
    """
    Creează o figură cu 3 subploturi pentru vizualizarea ratei de supraviețuire.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    
    Returns:
        str: Numele fișierului în care a fost salvat graficul
    """
    print("\n=== Generare vizualizări ===")
    print("-" * 50)
    
    # Creăm o figură cu 1 rând și 3 coloane
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Titlu general pentru întreaga figură
    fig.suptitle('Analiza supraviețuirii – Dataset Titanic', 
                 fontsize=15, fontweight='bold')
    
    # === Subplot 1: Rata de supraviețuire per sex ===
    print("Generare subplot 1: Supraviețuire per sex...")
    
    # Barplot pentru sex
    ax1 = axes[0]
    sns.barplot(
        data=titanic, 
        x='sex', 
        y='survived', 
        hue='sex', 
        ax=ax1,
        errorbar='ci',          # interval de încredere 95%
        palette=['#e74c3c', '#3498db'],  # roșu pentru female, albastru pentru male
        legend=False
    )
    
    # Personalizare subplot 1
    ax1.set_title('Supraviețuire per sex', fontsize=12)
    ax1.set_xlabel('Sex')
    ax1.set_ylabel('Rată de supraviețuire')
    ax1.set_ylim(0, 1)  # Limităm axa Y între 0 și 1 (0% - 100%)
    
    # Adăugăm valorile procentuale pe bare
    for i, bar in enumerate(ax1.patches):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width()/2.,  # centrul barei
            height + 0.02,                      # puțin deasupra barei
            f'{height:.1%}',                    # textul (procent)
            ha='center',                         # aliniere orizontală centru
            va='bottom'                          # aliniere verticală jos
        )
    
    # === Subplot 2: Rata de supraviețuire per clasă ===
    print("Generare subplot 2: Supraviețuire per clasă...")
    
    ax2 = axes[1]
    sns.barplot(
        data=titanic, 
        x='class', 
        y='survived', 
        hue='class', 
        ax=ax2,
        errorbar='ci', 
        order=['First', 'Second', 'Third'],  # ordinea corectă a claselor
        palette='Blues_d',                    # nuanțe de albastru
        legend=False
    )
    
    # Personalizare subplot 2
    ax2.set_title('Supraviețuire per clasă', fontsize=12)
    ax2.set_xlabel('Clasă')
    ax2.set_ylabel('Rată de supraviețuire')
    ax2.set_ylim(0, 1)
    
    # Adăugăm valorile procentuale pe bare
    for i, bar in enumerate(ax2.patches):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width()/2.,
            height + 0.02,
            f'{height:.1%}',
            ha='center',
            va='bottom'
        )
    
    # === Subplot 3: Rata per sex și clasă (interacțiune) ===
    print("Generare subplot 3: Supraviețuire per clasă și sex...")
    
    ax3 = axes[2]
    sns.barplot(
        data=titanic, 
        x='class', 
        y='survived', 
        hue='sex',
        ax=ax3, 
        errorbar='ci',
        order=['First', 'Second', 'Third'],
        palette=['#e74c3c', '#3498db']  # aceleași culori ca la subplot 1
    )
    
    # Personalizare subplot 3
    ax3.set_title('Supraviețuire per clasă și sex', fontsize=12)
    ax3.set_xlabel('Clasă')
    ax3.set_ylabel('Rată de supraviețuire')
    ax3.set_ylim(0, 1)
    ax3.legend(title='Sex', loc='upper right')
    
    # Ajustăm layout-ul pentru a evita suprapunerea
    plt.tight_layout()
    
    # Salvăm figura
    nume_fisier = 'titanic_analiza.png'
    plt.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"\nGrafic salvat în: {nume_fisier}")
    
    # Afișăm figura
    plt.show()
    
    return nume_fisier

def statistici_suplimentare(titanic: pd.DataFrame):
    """
    Calculează statistici suplimentare interesante.
    
    Args:
        titanic (pd.DataFrame): DataFrame-ul cu datele Titanic
    """
    print("\n=== Statistici suplimentare interesante ===")
    print("-" * 50)
    
    # 1. Supraviețuire în funcție de portul de îmbarcare
    print("\n1. Rata de supraviețuire per port de îmbarcare:")
    port_stats = titanic.groupby('embark_town', observed=True)['survived'].mean().round(3) * 100
    for port, rata in port_stats.items():
        print(f"   {port}: {rata:.1f}%")
    
    # 2. Supraviețuire în funcție de numărul de însoțitori (siblings/spouses)
    print("\n2. Rata de supraviețuire în funcție de numărul de însoțitori (siblings/spouses):")
    sibsp_stats = titanic.groupby('sibsp', observed=True)['survived'].mean().round(3) * 100
    for nr, rata in sibsp_stats.items():
        print(f"   {int(nr)} însoțitori: {rata:.1f}%")
    
    # 3. Supraviețuire în funcție de vârstă (grupată pe decade)
    print("\n3. Rata de supraviețuire pe grupe de vârstă:")
    titanic_copy = titanic.copy()
    titanic_copy['age_group'] = pd.cut(
        titanic_copy['age'], 
        bins=[0, 18, 30, 50, 100], 
        labels=['Copii (0-18)', 'Tineri (19-30)', 'Adulți (31-50)', 'Seniori (50+)']
    )
    age_stats = titanic_copy.groupby('age_group', observed=True)['survived'].mean().round(3) * 100
    for grupa, rata in age_stats.items():
        if not pd.isna(grupa):  # Ignorăm NaN
            print(f"   {grupa}: {rata:.1f}%")
    
    # 4. Cea mai mare și cea mai mică rată de supraviețuire
    print("\n4. Extreme:")
    max_grupa = age_stats.idxmax()
    min_grupa = age_stats.idxmin()
    print(f"   Cea mai mare rată: {max_grupa} ({age_stats[max_grupa]:.1f}%)")
    print(f"   Cea mai mică rată: {min_grupa} ({age_stats[min_grupa]:.1f}%)")

def concluzii():
    """
    Afișează concluziile finale ale analizei.
    """
    print("\n" + "="*60)
    print("CONCLUZII FINALE")
    print("="*60)
    
    concluzii_lista = [
        "1. Femeile au supraviețuit în proporție mult mai mare decât bărbații (∼74% vs ∼19%)",
        "   → Confirmă politica 'femei și copii primii' la bordul Titanicului",
        "",
        "2. Pasagerii din clasa I au avut cea mai mare rată de supraviețuire (∼63%)",
        "   → Acces prioritar la bărcile de salvare",
        "   → Cabinele lor erau situate mai aproape de puntea superioară",
        "",
        "3. Interacțiunea dintre sex și clasă este dramatică:",
        "   → Femei clasa I: ∼97% supraviețuire",
        "   → Bărbați clasa III: ∼13% supraviețuire",
        "",
        "4. Copiii au avut o rată mai mare de supraviețuire decât adulții",
        "   → Din nou, politica 'femei și copii primii'",
        "",
        "5. Aceste date reflectă inegalitățile sociale ale epocii edwardiene (1912)",
        "   și modul în care acestea au influențat șansele de supraviețuire"
    ]
    
    for linie in concluzii_lista:
        print(linie)
    
    print("\n" + "="*60)

def main():
    """
    Funcția principală care orchestrează întreaga analiză.
    """
    print("="*60)
    print("CERINȚA 3.6 - ANALIZA DATASET-ULUI TITANIC")
    print("="*60)
    
    # 1. Încărcare date
    titanic = incarca_si_exploreaza_datele()
    
    # 2. Analiză valori lipsă
    analiza_valori_lipsa(titanic)
    
    # 3. Analiză pe sexe
    analiza_supravietuire_sex(titanic)
    
    # 4. Analiză pe clase
    analiza_supravietuire_clasa(titanic)
    
    # 5. Tabel încrucișat sex și clasă
    tabel_incrucisat_sex_si_clasa(titanic)
    
    # 6. Statistici suplimentare
    statistici_suplimentare(titanic)
    
    # 7. Vizualizări
    vizualizare_supravietuire(titanic)
    
    # 8. Concluzii
    concluzii()
    
    print("\n" + "="*60)
    print("ANALIZĂ FINALIZATĂ CU SUCCES!")
    print("="*60)

if __name__ == "__main__":
    main()