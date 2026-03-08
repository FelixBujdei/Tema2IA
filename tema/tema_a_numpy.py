"""
Tema A - Operații matriceale cu NumPy
Autor: [Numele tău]
Data: [Data curentă]

Acest script implementează:
1. Generarea a două matrice aleatoare A (4×3) și B (3×5)
2. Calculul produsului matriceal C = A @ B
3. Statistici pe matricea C (sumă totală, medie pe coloane, maxim global)
4. (Bonus) Inversă și determinant pentru o matrice pătratică
"""

import numpy as np

def genereaza_matrice_aleatoare(rows: int, cols: int, seed: int = 42) -> np.ndarray:
    """
    Generează o matrice cu valori întregi aleatoare între 1 și 10.
    
    Args:
        rows (int): Numărul de rânduri
        cols (int): Numărul de coloane
        seed (int): Seed pentru reproductibilitate
    
    Returns:
        np.ndarray: Matricea generată
    """
    np.random.seed(seed)
    # randint(low, high, size) generează valori întregi între low și high-1
    matrice = np.random.randint(1, 11, size=(rows, cols))
    return matrice

def cerinta_a():
    """
    Rezolvă cerința A: Operații matriceale cu NumPy.
    """
    print("="*70)
    print("TEMA A - OPERAȚII MATRICEALE CU NUMPY")
    print("="*70)
    
    # 1. Generăm matricele aleatoare
    print("\n1. Generare matrice aleatoare:")
    print("-" * 40)
    
    A = genereaza_matrice_aleatoare(4, 3, seed=42)
    B = genereaza_matrice_aleatoare(3, 5, seed=123)  # seed diferit pentru varietate
    
    print(f"Matricea A (4×3):")
    print(A)
    print(f"\nMatricea B (3×5):")
    print(B)
    
    # Verificăm dimensiunile pentru înmulțire
    print(f"\nDimensiuni A: {A.shape}, B: {B.shape}")
    print(f"Pentru înmulțire A @ B: coloanele lui A (3) = rândurile lui B (3) ✓")
    
    # 2. Calculăm produsul matriceal C = A @ B
    print("\n2. Produs matriceal C = A @ B:")
    print("-" * 40)
    
    C = A @ B  # echivalent cu np.dot(A, B)
    print(f"Matricea C (4×5):")
    print(C)
    print(f"Dimensiune C: {C.shape}")
    
    # 3. Statistici pe matricea C
    print("\n3. Statistici pentru matricea C:")
    print("-" * 40)
    
    # Suma tuturor elementelor
    suma_totala = np.sum(C)
    print(f"a) Suma tuturor elementelor: {suma_totala}")
    
    # Media pe fiecare coloană (axis=0)
    medii_coloane = np.mean(C, axis=0)
    print(f"b) Media pe coloane (axis=0): {medii_coloane}")
    for i, medie in enumerate(medii_coloane):
        print(f"   Coloana {i}: {medie:.2f}")
    
    # Valoarea maximă globală
    max_global = np.max(C)
    poz_max = np.unravel_index(np.argmax(C), C.shape)
    print(f"c) Valoarea maximă globală: {max_global} (la poziția {poz_max})")
    
    # Statistici suplimentare
    print(f"\n   Statistici suplimentare:")
    print(f"   - Valoarea minimă: {np.min(C)}")
    print(f"   - Deviația standard: {np.std(C):.2f}")
    print(f"   - Mediana: {np.median(C):.2f}")

def bonusa():
    """
    (Bonus) Operații pe matrice pătratică: inversă și determinant.
    """
    print("\n" + "="*70)
    print("BONUS - Matrice pătratică: inversă și determinant")
    print("="*70)
    
    # 4. Generăm o matrice pătratică 3×3
    print("\n4. Matrice pătratică M (3×3):")
    print("-" * 40)
    
    M = np.array([
        [4, 7, 2],
        [3, 6, 1],
        [2, 5, 3]
    ])
    print("Matricea M:")
    print(M)
    
    # Calculăm determinantul
    det = np.linalg.det(M)
    print(f"\na) Determinantul matricei M: {det:.4f}")
    
    if abs(det) < 1e-10:
        print("   → Matricea este singulară (determinant ≈ 0) - nu are inversă!")
        return
    
    # Calculăm inversa
    M_inv = np.linalg.inv(M)
    print(f"\nb) Inversa matricei M:")
    print(M_inv)
    
    # Verificăm că M @ M_inv ≈ I (matricea identitate)
    I = M @ M_inv
    print(f"\nc) Verificare M @ M_inv:")
    print(I.round(4))
    
    # Verificăm cu np.allclose (toleranță pentru erori numerice)
    identitate = np.eye(3)
    este_identitate = np.allclose(I, identitate, rtol=1e-10, atol=1e-10)
    
    print(f"\nd) M @ M_inv este aproximativ matricea identitate? {este_identitate}")
    if este_identitate:
        print("   ✓ Verificare trecută - produsul este matricea identitate")
    else:
        print("   ✗ Verificare eșuată - erori numerice prea mari")
    
    # Proprietăți interesante
    print(f"\ne) Proprietăți:")
    print(f"   - det(M) × det(M_inv) = {det * np.linalg.det(M_inv):.4f} (ar trebui să fie 1)")
    print(f"   - (M_inv)_inv = M: {np.allclose(np.linalg.inv(M_inv), M)}")

def main():
    """
    Funcția principală.
    """
    cerinta_a()
    bonusa()
    
    print("\n" + "="*70)
    print("TEMA A FINALIZATĂ CU SUCCES!")
    print("="*70)

if __name__ == "__main__":
    main()