"""
Tema B - Analiza dataset-ului Tips cu Pandas
Autor: [Numele tău]
Data: [Data curentă]

Acest script analizează dataset-ul Tips care conține date despre bacșișuri
într-un restaurant. Coloanele sunt:
- total_bill: suma totală a facturii
- tip: bacșișul lăsat
- sex: genul clientului
- smoker: dacă era fumător
- day: ziua săptămânii
- time: Lunch/Dinner
- size: numărul de persoane
"""

import pandas as pd
import seaborn as sns
import numpy as np

def incarca_tips() -> pd.DataFrame:
    """
    Încarcă dataset-ul Tips din Seaborn.
    
    Returns:
        pd.DataFrame: DataFrame-ul cu datele Tips
    """
    print("=== Încărcare dataset Tips ===")
    print("-" * 50)
    
    tips = sns.load_dataset('tips')
    
    print(f"Dimensiune: {tips.shape[0]} mese × {tips.shape[1]} coloane")
    print("\nPrimele 3 înregistrări:")
    print(tips.head(3))
    
    return tips

def cerinta_b1(tips: pd.DataFrame):
    """
    Cerința B.1: Dimensiune, tipuri de date și statistici descriptive.
    
    Args:
        tips (pd.DataFrame): DataFrame-ul Tips
    """
    print("\n" + "="*70)
    print("B.1 - INFORMAȚII GENERALE")
    print("="*70)
    
    # Dimensiune
    print(f"\n1. Dimensiune: {tips.shape[0]} rânduri, {tips.shape[1]} coloane")
    
    # Tipuri de date
    print("\n2. Tipuri de date:")
    print(tips.dtypes)
    
    # Statistici descriptive
    print("\n3. Statistici descriptive (pentru coloane numerice):")
    print(tips.describe().round(2))
    
    # Statistici pentru coloane categorice
    print("\n4. Statistici pentru coloane categorice:")
    for col in ['sex', 'smoker', 'day', 'time']:
        print(f"\n   {col}:")
        print(tips[col].value_counts())

def cerinta_b2(tips: pd.DataFrame):
    """
    Cerința B.2: Bacșișul mediu per zi și per sex.
    
    Args:
        tips (pd.DataFrame): DataFrame-ul Tips
    """
    print("\n" + "="*70)
    print("B.2 - BACȘIȘUL MEDIU PER ZI ȘI PER SEX")
    print("="*70)
    
    # Bacșiș mediu per zi
    print("\n1. Bacșiș mediu per zi:")
    tips_zi = tips.groupby('day', observed=True)['tip'].agg(['mean', 'std', 'count']).round(2)
    tips_zi['mean'] = tips_zi['mean'].round(2)
    
    # Sortăm zilele în ordinea corectă
    ordine_zi = ['Thur', 'Fri', 'Sat', 'Sun']
    tips_zi = tips_zi.reindex(ordine_zi)
    
    print(tips_zi)
    
    # Interpretare
    zi_max = tips_zi['mean'].idxmax()
    zi_min = tips_zi['mean'].idxmin()
    print(f"\n   → Cea mai generoasă zi: {zi_max} (media ${tips_zi.loc[zi_max, 'mean']})")
    print(f"   → Cea mai puțin generoasă zi: {zi_min} (media ${tips_zi.loc[zi_min, 'mean']})")
    
    # Bacșiș mediu per sex
    print("\n2. Bacșiș mediu per sex:")
    tips_sex = tips.groupby('sex', observed=True)['tip'].agg(['mean', 'std', 'count']).round(2)
    print(tips_sex)
    
    # Bacșiș mediu per sex și zi (combinație)
    print("\n3. Bacșiș mediu per sex și zi:")
    tips_sex_zi = tips.groupby(['sex', 'day'], observed=True)['tip'].mean().round(2)
    print(tips_sex_zi)

def cerinta_b3(tips: pd.DataFrame) -> pd.DataFrame:
    """
    Cerința B.3: Adăugare coloană procent_bacsis.
    
    Args:
        tips (pd.DataFrame): DataFrame-ul Tips original
    
    Returns:
        pd.DataFrame: Copie cu coloana nouă
    """
    print("\n" + "="*70)
    print("B.3 - COLOANĂ NOUĂ: PROCENT_BACSIS")
    print("="*70)
    
    # Lucrăm pe o copie
    tips_extins = tips.copy()
    
    # Calculăm procentul bacșișului: (tip / total_bill) * 100
    # Rotunjim la 2 zecimale pentru lizibilitate
    tips_extins['procent_bacsis'] = (tips_extins['tip'] / tips_extins['total_bill'] * 100).round(2)
    
    print("Primele 5 înregistrări cu noua coloană:")
    print(tips_extins[['total_bill', 'tip', 'procent_bacsis', 'day', 'time']].head())
    
    # Statistici pentru procent
    print(f"\nStatistici procent bacșiș:")
    print(f"  - Media: {tips_extins['procent_bacsis'].mean():.2f}%")
    print(f"  - Deviația standard: {tips_extins['procent_bacsis'].std():.2f}%")
    print(f"  - Minim: {tips_extins['procent_bacsis'].min():.2f}%")
    print(f"  - Maxim: {tips_extins['procent_bacsis'].max():.2f}%")
    
    return tips_extins

def cerinta_b4(tips_extins: pd.DataFrame):
    """
    Cerința B.4: Cele mai generoase 5 mese.
    
    Args:
        tips_extins (pd.DataFrame): DataFrame cu coloana procent_bacsis
    """
    print("\n" + "="*70)
    print("B.4 - CELE MAI GENEROASE 5 MESE")
    print("="*70)
    
    # Sortăm după procent_bacsis descrescător și luăm primele 5
    top_5 = tips_extins.nlargest(5, 'procent_bacsis')[
        ['total_bill', 'tip', 'procent_bacsis', 'day', 'time', 'size']
    ]
    
    print("Top 5 mese cu cel mai mare procent de bacșiș:")
    print(top_5.to_string(index=False))
    
    # Cel mai mare bacșiș în valoare absolută (nu procent)
    top_5_abs = tips_extins.nlargest(5, 'tip')[
        ['total_bill', 'tip', 'procent_bacsis', 'day', 'time']
    ]
    
    print("\nTop 5 mese cu cel mai mare bacșiș (valoare absolută):")
    print(top_5_abs.to_string(index=False))

def cerinta_b5(tips: pd.DataFrame):
    """
    Cerința B.5: Mese per zi și per categorie de fumători.
    
    Args:
        tips (pd.DataFrame): DataFrame-ul Tips
    """
    print("\n" + "="*70)
    print("B.5 - MESE PER ZI ȘI PER CATEGORIE FUMĂTORI")
    print("="*70)
    
    # Group by cu două coloane: day și smoker
    mese_zi_fumator = tips.groupby(['day', 'smoker'], observed=True).size().reset_index(name='numar_mese')
    
    # Pivot pentru o vizualizare mai clară
    pivot = mese_zi_fumator.pivot(index='day', columns='smoker', values='numar_mese').fillna(0).astype(int)
    
    # Reindexăm pentru ordinea corectă a zilelor
    ordine_zi = ['Thur', 'Fri', 'Sat', 'Sun']
    pivot = pivot.reindex(ordine_zi)
    
    print("Număr mese per zi și per statut de fumător:")
    print(pivot)
    
    # Totaluri pe zile
    pivot['Total'] = pivot.sum(axis=1)
    print("\nCu total pe zi:")
    print(pivot)
    
    # Procente
    print("\nProcentul de fumători per zi:")
    for zi in ordine_zi:
        if zi in pivot.index:
            total = pivot.loc[zi, 'Total']
            fumatori = pivot.loc[zi, 'Yes']
            procent = (fumatori / total * 100) if total > 0 else 0
            print(f"  {zi}: {fumatori}/{total} = {procent:.1f}% fumători")

def main():
    """
    Funcția principală.
    """
    print("="*70)
    print("TEMA B - ANALIZA DATASET-ULUI TIPS CU PANDAS")
    print("="*70)
    
    # Încărcare date
    tips = incarca_tips()
    
    # B.1
    cerinta_b1(tips)
    
    # B.2
    cerinta_b2(tips)
    
    # B.3
    tips_extins = cerinta_b3(tips)
    
    # B.4
    cerinta_b4(tips_extins)
    
    # B.5
    cerinta_b5(tips)
    
    print("\n" + "="*70)
    print("TEMA B FINALIZATĂ CU SUCCES!")
    print("="*70)

if __name__ == "__main__":
    main()