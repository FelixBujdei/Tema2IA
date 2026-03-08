"""
Tema D (Bonus) - Raport comparativ Iris
Autor: [Numele tău]
Data: [Data curentă]

Acest script generează două vizualizări avansate:
1. Pairplot complet pentru dataset-ul Iris
2. Figura cu 4 violinplot-uri (câte unul pentru fiecare variabilă numerică)
"""

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def configureaza_stil():
    """
    Configurează stilul general al graficelor.
    """
    sns.set_theme(style='whitegrid', palette='Set2')
    plt.rcParams['figure.figsize'] = (12, 10)

def genereaza_pairplot() -> str:
    """
    Generează pairplot pentru dataset-ul Iris.
    
    Returns:
        str: Numele fișierului salvat
    """
    print("\n" + "="*70)
    print("D.1 - PAIRPLOT COMPLET PENTRU IRIS")
    print("="*70)
    
    # Încărcăm datele
    iris = sns.load_dataset('iris')
    print(f"Date încărcate: {len(iris)} înregistrări, {len(iris.columns)} coloane")
    
    # Generăm pairplot
    print("\nGenerare pairplot...")
    g = sns.pairplot(
        iris,
        hue='species',
        diag_kind='kde',          # pe diagonală: KDE în loc de histogramă
        markers=['o', 's', 'D'],   # markeri diferiți pentru fiecare specie
        palette='Set1',
        plot_kws={
            'alpha': 0.7,
            's': 50,                # size for scatter
            'edgecolor': 'black',
            'linewidth': 0.5
        },
        diag_kws={
            'fill': True,
            'alpha': 0.5
        }
    )
    
    # Adăugăm titlu
    g.fig.suptitle('Pairplot complet - Dataset Iris\n(relații între toate variabilele)', 
                   y=1.02, fontsize=14, fontweight='bold')
    
    # Salvăm
    nume_fisier = 'pairplot_iris.png'
    g.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"Pairplot salvat în: {nume_fisier}")
    
    # Afișăm
    plt.show()
    
    return nume_fisier

def genereaza_violinplot_uri() -> str:
    """
    Generează o figură cu 4 violinplot-uri (câte unul pentru fiecare variabilă).
    
    Returns:
        str: Numele fișierului salvat
    """
    print("\n" + "="*70)
    print("D.2 - VIOLINPLOT-URI PENTRU TOATE VARIABILELE")
    print("="*70)
    
    # Încărcăm datele
    iris = sns.load_dataset('iris')
    
    # Definim variabilele și titlurile
    variabile = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    titluri = [
        'Lungime sepală (cm)',
        'Lățime sepală (cm)',
        'Lungime petală (cm)',
        'Lățime petală (cm)'
    ]
    
    # Creăm figura cu 1 rând și 4 coloane
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    fig.suptitle('Distribuția variabilelor pe specii - Violinplot', 
                 fontsize=16, fontweight='bold', y=1.05)
    
    # Culori pentru specii
    culori = {'setosa': '#e74c3c', 'versicolor': '#3498db', 'virginica': '#2ecc71'}
    
    # Generăm câte un violinplot pentru fiecare variabilă
    for i, (var, titlu) in enumerate(zip(variabile, titluri)):
        ax = axes[i]
        
        # Violinplot cu Seaborn
        sns.violinplot(
            data=iris,
            x='species',
            y=var,
            palette=culori.values(),
            inner='quart',           # arată quartilele în interior
            ax=ax
        )
        
        # Personalizare
        ax.set_title(titlu, fontsize=12)
        ax.set_xlabel('Specie')
        if i == 0:
            ax.set_ylabel('Valoare (cm)')
        else:
            ax.set_ylabel('')
        
        # Adăugăm valorile medii
        for j, specie in enumerate(['setosa', 'versicolor', 'virginica']):
            mean_val = iris[iris['species'] == specie][var].mean()
            ax.text(j, mean_val + 0.1, f'{mean_val:.2f}', 
                   ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # Ajustăm layout
    plt.tight_layout()
    
    # Salvăm
    nume_fisier = 'violinplot_iris.png'
    plt.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"Violinplot-uri salvate în: {nume_fisier}")
    
    # Afișăm
    plt.show()
    
    return nume_fisier

def analiza_comparativa():
    """
    Afișează o analiză comparativă a speciilor.
    """
    print("\n" + "="*70)
    print("ANALIZĂ COMPARATIVĂ A SPECIILOR")
    print("="*70)
    
    iris = sns.load_dataset('iris')
    
    # Calculăm mediile pentru fiecare specie
    medii = iris.groupby('species').mean().round(2)
    
    print("\nMedii pe specii:")
    print(medii)
    
    # Diferențe cheie
    print("\nObservații cheie:")
    print("1. Setosa se distinge clar prin petale mici:")
    print(f"   - petal_length: {medii.loc['setosa', 'petal_length']} cm")
    print(f"   - petal_width: {medii.loc['setosa', 'petal_width']} cm")
    
    print("\n2. Versicolor și Virginica au suprapuneri parțiale:")
    print(f"   - Versicolor petal_length: {medii.loc['versicolor', 'petal_length']} cm")
    print(f"   - Virginica petal_length: {medii.loc['virginica', 'petal_length']} cm")
    
    print("\n3. Lățimea sepalei este similară între specii:")
    print(f"   - Setosa: {medii.loc['setosa', 'sepal_width']} cm")
    print(f"   - Versicolor: {medii.loc['versicolor', 'sepal_width']} cm")
    print(f"   - Virginica: {medii.loc['virginica', 'sepal_width']} cm")

def main():
    """
    Funcția principală.
    """
    print("="*70)
    print("TEMA D (BONUS) - RAPORT COMPARATIV IRIS")
    print("="*70)
    
    configureaza_stil()
    
    # 1. Pairplot
    fisier1 = genereaza_pairplot()
    
    # 2. Violinplot-uri
    fisier2 = genereaza_violinplot_uri()
    
    # 3. Analiză
    analiza_comparativa()
    
    print("\n" + "="*70)
    print("TEMA D FINALIZATĂ CU SUCCES!")
    print(f"Fișiere generate:")
    print(f"  - {fisier1}")
    print(f"  - {fisier2}")
    print("="*70)

if __name__ == "__main__":
    main()