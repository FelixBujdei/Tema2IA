"""
Cerința 3.2 - Explorarea dataset-ului Iris cu Pandas
Autor: [Numele tău]
Data: [Data curentă]
"""

import pandas as pd
import seaborn as sns

def main():
   
    print("=== Încărcare dataset Iris ===")
    print("-" * 50)
    iris = sns.load_dataset('iris')
    print("Dataset încărcat cu succes!")
    
    
    print("\n=== Primele 5 înregistrări ===")
    print("-" * 50)
    print(iris.head())
    """
    Exemplu output:
       sepal_length  sepal_width  petal_length  petal_width species
    0           5.1          3.5           1.4          0.2  setosa
    1           4.9          3.0           1.4          0.2  setosa
    """
    
    print("\n=== Ultimele 3 înregistrări ===")
    print("-" * 50)
    print(iris.tail(3))
    
    print("\n=== Informații generale ===")
    print("-" * 50)
    print(f"Dimensiune: {iris.shape[0]} linii × {iris.shape[1]} coloane")
    print(f"Coloane: {iris.columns.tolist()}")
    
    print(f"\nTipuri de date:")
    print(iris.dtypes)
    
    print(f"\nValori lipsă pe coloană:")
    print(iris.isnull().sum())  
    
    print("\n=== Statistici descriptive ===")
    print("-" * 50)
    print(iris.describe().round(2))
    
    
    print("\n=== Distribuția speciilor ===")
    print("-" * 50)
    specii_counts = iris['species'].value_counts()
    print(specii_counts)
    print(f"Fiecare specie are exact {specii_counts.iloc[0]} înregistrări")
    
   
    print("\n=== Flori Setosa cu lungimea sepalei > 5 cm ===")
    print("-" * 50)
  
    setosa_mare = iris.loc[(iris['species'] == 'setosa') & 
                           (iris['sepal_length'] > 5.0)]
    print(f"Număr înregistrări: {len(setosa_mare)}")
    print(setosa_mare.head())
    
    
    print("\n=== Medie per specie ===")
    print("-" * 50)
    
    medie_per_specie = iris.groupby('species').mean(numeric_only=True).round(2)
    print(medie_per_specie)
    """
    Observații:
    - Setosa are petalele cele mai mici
    - Virginica are petalele cele mai mari
    - Lățimea sepalei este similară între specii
    """
    
    
    print("\n=== Raport lungime/lățime petală ===")
    print("-" * 50)
    
    iris_extins = iris.copy()
    
  
    iris_extins['raport_petala'] = (iris_extins['petal_length'] / 
                                    iris_extins['petal_width']).round(2)
    
    print("Primele 5 înregistrări cu raportul calculat:")
    print(iris_extins[['species', 'petal_length', 'petal_width', 
                       'raport_petala']].head())
    
    
    print(f"\nStatistici raport petală:")
    print(f"Media raportului: {iris_extins['raport_petala'].mean():.2f}")
    print(f"Raportul maxim: {iris_extins['raport_petala'].max():.2f}")
    print(f"Raportul minim: {iris_extins['raport_petala'].min():.2f}")
    
    
    print("\n=== Alte analize ===")
    print("-" * 50)
    
    
    max_petala = iris.groupby('species')['petal_length'].max()
    print("Lungimea maximă a petalei per specie:")
    print(max_petala)
    
    
    std_per_specie = iris.groupby('species')[['sepal_length', 'petal_length']].std().round(2)
    print("\nDeviația standard (variabilitatea) per specie:")
    print(std_per_specie)
    """
    Interpretare:
    - Setosa are cea mai mică variabilitate
    - Versicolor și Virginica au variabilitate mai mare
    """

if __name__ == "__main__":
    main()