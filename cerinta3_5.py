"""
Cerința 3.5 - Heatmap de corelație cu Seaborn
Autor: [Numele tău]
Data: [Data curentă]

Acest script calculează și vizualizează matricea de corelație Pearson
pentru dataset-ul Iris, folosind:
- NumPy pentru manipularea matricei
- Pandas pentru calculul corelației
- Seaborn pentru heatmap
- Matplotlib pentru personalizare

Coeficientul de corelație Pearson măsoară relația liniară între variabile:
- +1.0: corelație pozitivă perfectă
- 0: nicio corelație liniară
- -1.0: corelație negativă perfectă
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def incarca_si_pregateste_datele() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Încarcă dataset-ul Iris și separă datele numerice.
    
    Returns:
        tuple: (iris_complet, iris_numeric) unde:
            - iris_complet: DataFrame-ul original cu toate coloanele
            - iris_numeric: DataFrame-ul doar cu coloanele numerice
    """
    print("=== Încărcare dataset Iris ===")
    print("-" * 50)
    
    # Încărcare dataset
    iris = sns.load_dataset('iris')
    
    print("Primele 3 înregistrări din dataset:")
    print(iris.head(3))
    
    # Eliminăm coloana categorică 'species'
    # Corelația Pearson se calculează DOAR pe variabile numerice!
    iris_numeric = iris.drop(columns='species')
    
    print(f"\nColoane numerice: {iris_numeric.columns.tolist()}")
    print(f"Dimensiune matrice numerică: {iris_numeric.shape}")
    
    return iris, iris_numeric

def calculeaza_corelatia(iris_numeric: pd.DataFrame) -> pd.DataFrame:
    """
    Calculează matricea de corelație Pearson.
    
    Args:
        iris_numeric (pd.DataFrame): DataFrame cu datele numerice
    
    Returns:
        pd.DataFrame: Matricea de corelație
    """
    print("\n=== Calcul matrice corelație Pearson ===")
    print("-" * 50)
    
    # Calculăm corelația Pearson
    # method='pearson' este implicit, dar îl specificăm pentru claritate
    corelatie = iris_numeric.corr(method='pearson')
    
    print("Matricea de corelație (raw):")
    print(corelatie.round(3))
    
    return corelatie

def interpreteaza_corelatia(corelatie: pd.DataFrame):
    """
    Interpretează valorile din matricea de corelație.
    
    Args:
        corelatie (pd.DataFrame): Matricea de corelație
    """
    print("\n=== Interpretarea coeficienților de corelație ===")
    print("-" * 50)
    
    """
    Scala de interpretare pentru |r|:
    0.00 - 0.19: corelație foarte slabă
    0.20 - 0.39: corelație slabă
    0.40 - 0.59: corelație moderată
    0.60 - 0.79: corelație puternică
    0.80 - 1.00: corelație foarte puternică
    """
    
    print("Scala de interpretare:")
    print("  |r| < 0.2:  corelație foarte slabă")
    print("  0.2 - 0.39: corelație slabă")
    print("  0.4 - 0.59: corelație moderată")
    print("  0.6 - 0.79: corelație puternică")
    print("  |r| > 0.8:  corelație foarte puternică")
    
    print("\nAnaliza perechilor de variabile:")
    print("-" * 30)
    
    # Iterăm prin triunghiul superior al matricei
    for i in range(len(corelatie.columns)):
        for j in range(i+1, len(corelatie.columns)):
            var1 = corelatie.columns[i]
            var2 = corelatie.columns[j]
            val = corelatie.iloc[i, j]
            
            # Determinăm tipul și puterea corelației
            if val > 0:
                tip = "pozitivă"
            else:
                tip = "negativă"
            
            abs_val = abs(val)
            if abs_val >= 0.8:
                putere = "foarte puternică"
            elif abs_val >= 0.6:
                putere = "puternică"
            elif abs_val >= 0.4:
                putere = "moderată"
            elif abs_val >= 0.2:
                putere = "slabă"
            else:
                putere = "foarte slabă"
            
            print(f"{var1} ↔ {var2}: {putere} {tip} ({val:.3f})")
    
 
    print("\nCele mai puternice corelații:")
    print("-" * 30)
    
  
    perechi = []
    for i in range(len(corelatie.columns)):
        for j in range(i+1, len(corelatie.columns)):
            perechi.append({
                'var1': corelatie.columns[i],
                'var2': corelatie.columns[j],
                'val': corelatie.iloc[i, j],
                'abs_val': abs(corelatie.iloc[i, j])
            })
    
    # Sortăm după valoarea absolută și luăm primele 3
    perechi_sortate = sorted(perechi, key=lambda x: x['abs_val'], reverse=True)[:3]
    
    for i, per in enumerate(perechi_sortate, 1):
        print(f"{i}. {per['var1']} - {per['var2']}: {per['val']:.3f}")

def vizualizeaza_heatmap(corelatie: pd.DataFrame) -> str:
    """
    Creează și salvează heatmap-ul de corelație.
    
    Args:
        corelatie (pd.DataFrame): Matricea de corelație
    
    Returns:
        str: Numele fișierului salvat
    """
    print("\n=== Generare heatmap corelație ===")
    print("-" * 50)
    
   
    fig, ax = plt.subplots(figsize=(10, 8))
    
   
    mask = np.triu(np.ones(corelatie.shape, dtype=bool), k=1)
    
    # Generăm heatmap-ul
    sns.heatmap(
        corelatie,
        mask=mask,                    # ascunde triunghiul superior
        annot=True,                    # afișează valorile în celule
        fmt='.2f',                      # format cu 2 zecimale
        cmap='RdYlGn',                  # colormap: Roșu (negativ) → Galben → Verde (pozitiv)
        vmin=-1, vmax=1,                # fixăm scala la [-1, +1]
        square=True,                    # celule pătrate
        linewidths=0.8,                 # linii între celule
        cbar_kws={
            'label': 'Coeficient Pearson',
            'shrink': 0.8                # dimensiunea colorbar-ului
        },
        annot_kws={
            'size': 10,                  # dimensiunea textului în celule
            'weight': 'bold'              # text bold
        },
        ax=ax
    )
    
    # Personalizăm titlul
    ax.set_title(
        'Matricea de corelație – Dataset Iris\n(coeficient Pearson)', 
        fontsize=14, 
        fontweight='bold',
        pad=20
    )
    
    # Adăugăm o explicație sub grafic
    plt.figtext(
        0.5, -0.05,
        'Interpretare: Roșu = corelație negativă, Verde = corelație pozitivă\n'
        'Cu cât culoarea este mai intensă, cu atât corelația este mai puternică',
        ha='center',
        fontsize=10,
        style='italic',
        bbox={'facecolor': 'lightgray', 'alpha': 0.5, 'pad': 5}
    )
    
    # Ajustăm layout-ul
    plt.tight_layout()
    
    # Salvăm figura
    nume_fisier = 'heatmap_corelatie_iris.png'
    plt.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"Heatmap salvat în: {nume_fisier}")
    
    # Afișăm figura
    plt.show()
    
    return nume_fisier

def vizualizeaza_matrice_completa(corelatie: pd.DataFrame) -> str:
    """
    Creează o vizualizare alternativă cu matricea completă (fără mască).
    
    Args:
        corelatie (pd.DataFrame): Matricea de corelație
    
    Returns:
        str: Numele fișierului salvat
    """
    print("\n=== Generare heatmap complet (fără mască) ===")
    print("-" * 50)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Heatmap complet (fără mască)
    sns.heatmap(
        corelatie,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',                # alt colormap: albastru (negativ) → roșu (pozitiv)
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.8,
        cbar_kws={'label': 'Coeficient Pearson'},
        annot_kws={'size': 10},
        ax=ax
    )
    
    ax.set_title(
        'Matricea de corelație completă – Dataset Iris', 
        fontsize=14, 
        fontweight='bold'
    )
    
    plt.tight_layout()
    nume_fisier = 'heatmap_corelatie_completa_iris.png'
    plt.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"Heatmap complet salvat în: {nume_fisier}")
    plt.show()
    
    return nume_fisier

def analizeaza_relatii_specifice(iris: pd.DataFrame):
    """
    Analizează în detaliu relațiile dintre variabilele specifice.
    
    Args:
        iris (pd.DataFrame): DataFrame-ul complet cu datele Iris
    """
    print("\n=== Analiza detaliată a relațiilor dintre variabile ===")
    print("-" * 50)
    
    # 1. Relația dintre lungimea petalei și lungimea sepalei
    corel_pl_sl = iris['petal_length'].corr(iris['sepal_length'])
    print(f"1. Corelația dintre lungimea petalei și lungimea sepalei: {corel_pl_sl:.3f}")
    print("   → Florile cu sepal lung au tendința de a avea și petală lungă")
    
    # 2. Relația dintre lățimea petalei și lungimea petalei
    corel_pw_pl = iris['petal_width'].corr(iris['petal_length'])
    print(f"\n2. Corelația dintre lățimea petalei și lungimea petalei: {corel_pw_pl:.3f}")
    print("   → Corelație foarte puternică - petalele lungi sunt și late")
    
    # 3. Relația dintre lățimea sepalei și celelalte variabile
    corel_sw_sl = iris['sepal_width'].corr(iris['sepal_length'])
    corel_sw_pl = iris['sepal_width'].corr(iris['petal_length'])
    corel_sw_pw = iris['sepal_width'].corr(iris['petal_width'])
    
    print(f"\n3. Corelațiile lățimii sepalei:")
    print(f"   - cu lungimea sepalei: {corel_sw_sl:.3f}")
    print(f"   - cu lungimea petalei: {corel_sw_pl:.3f}")
    print(f"   - cu lățimea petalei: {corel_sw_pw:.3f}")
    print("   → Lățimea sepalei este relativ independentă de celelalte dimensiuni")
    
    # 4. Analiză pe specii
    print("\n4. Variația corelațiilor între specii:")
    for specie in iris['species'].unique():
        subset = iris[iris['species'] == specie]
        corel = subset['petal_length'].corr(subset['petal_width'])
        print(f"   {specie}: corelație petală L/W = {corel:.3f}")

def identificare_outliers(corelatie: pd.DataFrame):
    """
    Identifică valori interesante în matricea de corelație.
    
    Args:
        corelatie (pd.DataFrame): Matricea de corelație
    """
    print("\n=== Identificare pattern-uri interesante ===")
    print("-" * 50)
    
    # Cea mai puternică corelație pozitivă
    max_poz = corelatie[corelatie < 1.0].max().max()
    max_poz_loc = corelatie[corelatie == max_poz].stack().index[0]
    print(f"Cea mai puternică corelație pozitivă:")
    print(f"  {max_poz_loc[0]} ↔ {max_poz_loc[1]}: {max_poz:.3f}")
    
    # Cea mai puternică corelație negativă
    max_neg = corelatie.min().min()
    max_neg_loc = corelatie[corelatie == max_neg].stack().index[0]
    print(f"\nCea mai puternică corelație negativă:")
    print(f"  {max_neg_loc[0]} ↔ {max_neg_loc[1]}: {max_neg:.3f}")
    
    # Cea mai apropiată de zero
    closest_to_zero = corelatie[corelatie != 0].abs().min().min()
    closest_loc = corelatie[corelatie.abs() == closest_to_zero].stack().index[0]
    print(f"\nCea mai slabă corelație (aproape de 0):")
    print(f"  {closest_loc[0]} ↔ {closest_loc[1]}: {corelatie.loc[closest_loc[0], closest_loc[1]]:.3f}")

def main():
    """
    Funcția principală care orchestrează întreaga analiză.
    """
    print("="*60)
    print("CERINȚA 3.5 - HEATMAP DE CORELAȚIE CU SEABORN")
    print("="*60)
    
    # 1. Încărcare și pregătire date
    iris, iris_numeric = incarca_si_pregateste_datele()
    
    # 2. Calcul matrice corelație
    corelatie = calculeaza_corelatia(iris_numeric)
    
    # 3. Interpretare corelații
    interpreteaza_corelatia(corelatie)
    
    # 4. Vizualizare heatmap cu mască
    fisier1 = vizualizeaza_heatmap(corelatie)
    
    # 5. Vizualizare alternativă (completă)
    fisier2 = vizualizeaza_matrice_completa(corelatie)
    
    # 6. Analiză detaliată a relațiilor
    analizeaza_relatii_specifice(iris)
    
    # 7. Identificare pattern-uri
    identificare_outliers(corelatie)
    
    # 8. Concluzii
    print("\n" + "="*60)
    print("CONCLUZII FINALE")
    print("="*60)
    
    concluzii = [
        "1. Corelații foarte puternice între dimensiunile petalei:",
        "   - petal_length ↔ petal_width: 0.96 (corelație aproape perfectă)",
        "   → Forma petalei este conservată: petalele lungi sunt și late",
        "",
        "2. Corelații puternice între petală și sepal:",
        "   - petal_length ↔ sepal_length: 0.87",
        "   → Dimensiunile generale ale florii sunt corelate",
        "",
        "3. Lățimea sepalei este un caz special:",
        "   - Corelații slabe cu toate celelalte variabile (∼ -0.1 până la 0.2)",
        "   → Această dimensiune variază independent de restul",
        "",
        "4. Utilitatea în clasificare:",
        "   - Speciile pot fi diferențiate clar folosind dimensiunile petalei",
        "   - Lățimea sepalei aduce informație suplimentară, fiind independentă"
    ]
    
    for linie in concluzii:
        print(linie)
    
    print("\n" + "="*60)
    print(f"ANALIZĂ FINALIZATĂ! Fișiere generate:")
    print(f"  - {fisier1}")
    print(f"  - {fisier2}")
    print("="*60)

if __name__ == "__main__":
    # Setăm un stil frumos pentru toate graficele
    sns.set_theme(style='white')
    
    # Rulăm funcția principală
    main()