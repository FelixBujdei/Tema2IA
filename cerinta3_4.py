"""
Cerința 3.4 - Vizualizarea distribuțiilor cu Seaborn
Autor: [Numele tău]
Data: [Data curentă]
"""

import seaborn as sns
import matplotlib.pyplot as plt

def main():
    
    sns.set_theme(style='whitegrid', palette='Set2')
    
    
    print("Încărcare dataset-uri...")
    iris = sns.load_dataset('iris')
    tips = sns.load_dataset('tips')
    
    print(f"Dataset Iris: {iris.shape[0]} înregistrări, {iris.shape[1]} coloane")
    print(f"Dataset Tips: {tips.shape[0]} înregistrări, {tips.shape[1]} coloane")
    print("\nTips conține date despre bacșișuri în restaurante:")
    print("- total_bill: suma facturii")
    print("- tip: bacșișul lăsat")
    print("- sex: genul clientului")
    print("- smoker: dacă era fumător")
    print("- day: ziua săptămânii")
    print("- time: Lunch/Dinner")
    print("- size: numărul de persoane")
    
    # Creăm o figură cu 2x2 subploturi
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Vizualizarea distribuțiilor cu Seaborn', 
                 fontsize=16, fontweight='bold')
    
    print("\nGenerare Subplot 1: Histogramă cu KDE pentru Iris...")
    
    sns.histplot(data=iris, 
                 x='petal_length', 
                 hue='species', 
                 kde=True, 
                 bins=15, 
                 ax=axes[0, 0])
    
    axes[0, 0].set_title('Distribuția lungimii petalei pe specii')
    axes[0, 0].set_xlabel('Lungime petală (cm)')
    
    """
    KDE (Kernel Density Estimation) = curbă netezită care estimează distribuția
    - Mai informativ decât histograma singură
    - Arată forma distribuției: unimodală, bimodală, etc.
    """
    
    print("Generare Subplot 2: Boxplot pentru Iris...")
    
    sns.boxplot(data=iris, 
                x='species', 
                y='sepal_length', 
                ax=axes[0, 1])
    
    axes[0, 1].set_title('Boxplot – lungimea sepalei pe specii')
    axes[0, 1].set_xlabel('Specie')
    axes[0, 1].set_ylabel('Lungime sepală (cm)')
    
    """
    Interpretare boxplot:
    - Linia din mijloc = mediana (50% dintre valori sunt sub această linie)
    - Cutia = IQR (intervalul interquartilic: 25% - 75%)
    - Mustățile = 1.5 * IQR în afara cutiei
    - Punctele = outlieri (valori extreme)
    """
    
    print("Generare Subplot 3: Violinplot pentru Iris...")
    
    sns.violinplot(data=iris, 
                   x='species', 
                   y='petal_width', 
                   inner='quart', 
                   ax=axes[1, 0])
    
    axes[1, 0].set_title('Violinplot – lățimea petalei pe specii')
    axes[1, 0].set_xlabel('Specie')
    axes[1, 0].set_ylabel('Lățime petală (cm)')
    
    """
    Violinplot = boxplot + KDE
    - Partea lată = densitate mare de date
    - Partea îngustă = densitate mică
    - Mai informativ decât boxplot-ul simplu
    """
    
    print("Generare Subplot 4: Boxplot pentru Tips...")
    
    ordine_zile = ['Thur', 'Fri', 'Sat', 'Sun']
    
    sns.boxplot(data=tips, 
                x='day', 
                y='tip', 
                order=ordine_zile,  # specificăm ordinea
                ax=axes[1, 1])
    
    axes[1, 1].set_title('Distribuția bacșișurilor per zi (Tips)')
    axes[1, 1].set_xlabel('Zi')
    axes[1, 1].set_ylabel('Bacșiș ($)')
    
    """
    Observații pentru Tips:
    - Weekend-ul (Sâmbătă, Duminică) pare să aibă bacșișuri mai mari
    - Vineri are cea mai mare variabilitate?
    - Există outlieri în toate zilele
    """
    
    plt.tight_layout()
    
    plt.savefig('distributii_seaborn.png', dpi=150, bbox_inches='tight')
    print("\nGraficul a fost salvat în fișierul 'distributii_seaborn.png'")
    
    plt.show()
    
    print("\n=== Statistici bacșișuri per zi (Tips) ===")
    tips_stats = tips.groupby('day')['tip'].agg(['mean', 'median', 'std']).round(2)
    print(tips_stats)

if __name__ == "__main__":
    main()