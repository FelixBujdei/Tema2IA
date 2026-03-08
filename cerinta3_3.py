"""
Cerința 3.3 - Grafice de bază cu Matplotlib
Autor: [Numele tău]
Data: [Data curentă]
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def main():
   
    iris = sns.load_dataset('iris')
    
   
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
   
    fig.suptitle('Tipuri de grafice Matplotlib – Dataset Iris', 
                 fontsize=16, fontweight='bold')
    
   
    print("Generare subplot 1: Grafic linie...")
    
   
    medii = iris.groupby('species')['sepal_length'].mean()
    
  
    axes[0, 0].plot(medii.index, medii.values, 
                    marker='o',           # marker rotund
                    linewidth=2,          # grosime linie
                    markersize=8,          # dimensiune marker
                    color='steelblue',     # culoare albastru-deschis
                    linestyle='-')         # linie continuă
    
    axes[0, 0].set_title('Media lungimii sepalei per specie')
    axes[0, 0].set_xlabel('Specie')
    axes[0, 0].set_ylabel('Lungime sepală (cm)')
    axes[0, 0].grid(True, alpha=0.3)      
    
   
    print("Generare subplot 2: Grafic scatter...")
    
    
    culori = {
        'setosa': '#e74c3c',      # roșu
        'versicolor': '#3498db',  # albastru
        'virginica': '#2ecc71'     # verde
    }
    
    
    for specie, culoare in culori.items():
        # Filtrăm datele pentru specia curentă
        subset = iris[iris['species'] == specie]
        
      
        axes[0, 1].scatter(subset['petal_length'], 
                           subset['petal_width'], 
                           label=specie.capitalize(),  # etichetă pentru legendă
                           color=culoare, 
                           alpha=0.7, 
                           s=50)
    
    axes[0, 1].set_title('Lungime vs. lățime petală pe specii')
    axes[0, 1].set_xlabel('Lungime petală (cm)')
    axes[0, 1].set_ylabel('Lățime petală (cm)')
    axes[0, 1].legend()  # afișăm legenda
    axes[0, 1].grid(True, alpha=0.3)
    
    print("Generare subplot 3: Grafic bare...")
    
    numar_per_specie = iris['species'].value_counts()
    
    bars = axes[1, 0].bar(numar_per_specie.index, 
                          numar_per_specie.values, 
                          color=['#e74c3c', '#3498db', '#2ecc71'], 
                          edgecolor='black',     # contur negru
                          alpha=0.8)
    
    # Adăugăm valorile deasupra barelor
    for bar in bars:
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',  # valoarea ca string
                        ha='center',        # aliniere orizontală centru
                        va='bottom')        # aliniere verticală jos
    
    axes[1, 0].set_title('Număr de flori per specie')
    axes[1, 0].set_xlabel('Specie')
    axes[1, 0].set_ylabel('Număr de înregistrări')
    axes[1, 0].set_ylim(0, 60)  
    
   
    print("Generare subplot 4: Histogramă...")
    
   
    axes[1, 1].hist(iris['sepal_length'], 
                    bins=20, 
                    color='steelblue', 
                    edgecolor='black', 
                    alpha=0.7)
    
    medie_sepala = iris['sepal_length'].mean()
    

    axes[1, 1].axvline(medie_sepala, 
                       color='red', 
                       linestyle='--', 
                       linewidth=2, 
                       label=f'Media: {medie_sepala:.2f} cm')
    
    axes[1, 1].set_title('Distribuția lungimii sepalei')
    axes[1, 1].set_xlabel('Lungime sepală (cm)')
    axes[1, 1].set_ylabel('Frecvență')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    
    plt.tight_layout()
    
    plt.savefig('grafice_iris_matplotlib.png', dpi=150, bbox_inches='tight')
    print("\nGraficul a fost salvat în fișierul 'grafice_iris_matplotlib.png'")
    
    
    plt.show()
    
    print("\nObservații despre grafice:")
    print("- Graficul linie arată că speciile au lungimi medii diferite ale sepalei")
    print("- Scatter-ul evidențiază că petalele setosa sunt mult mai mici")
    print("- Histograma arată o distribuție aproximativ normală a lungimii sepalei")

if __name__ == "__main__":
    main()