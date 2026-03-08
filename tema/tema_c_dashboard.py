"""
Tema C - Dashboard de vizualizare pentru dataset-ul Tips
Autor: [Numele tău]
Data: [Data curentă]

Acest script creează o figură cu 2×2 subploturi pentru vizualizarea
diferitelor aspecte ale dataset-ului Tips:
1. Scatter: total_bill vs tip, colorat după sex
2. Boxplot: distribuția total_bill per day
3. Histogramă: distribuția tip, cu hue='time' și KDE
4. Barplot: bacșișul mediu per day
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def configureaza_stil():
    """
    Configurează stilul general al graficelor.
    """
    sns.set_theme(style='whitegrid')
    plt.rcParams['figure.figsize'] = (14, 10)
    plt.rcParams['font.size'] = 10

def creaza_dashboard():
    """
    Creează dashboard-ul cu 4 subploturi.
    
    Returns:
        str: Numele fișierului salvat
    """
    print("="*70)
    print("TEMA C - DASHBOARD VIZUALIZARE TIPS")
    print("="*70)
    
    # Încărcăm datele
    print("\nÎncărcare dataset Tips...")
    tips = sns.load_dataset('tips')
    print(f"Încărcate {len(tips)} înregistrări")
    
    # Creăm figura cu 2×2 subploturi
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Dashboard Analiză Tips - Bacșișuri în Restaurant', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # === Subplot 1: Scatter total_bill vs tip, colorat după sex ===
    print("\n1. Generare scatter plot (total_bill vs tip)...")
    ax1 = axes[0, 0]
    
    # Definim culorile pentru sex
    culori_sex = {'Male': '#3498db', 'Female': '#e74c3c'}
    
    # Iterăm prin sexe pentru a colora diferit
    for sex, culoare in culori_sex.items():
        subset = tips[tips['sex'] == sex]
        ax1.scatter(
            subset['total_bill'], 
            subset['tip'], 
            label=sex,
            color=culoare,
            alpha=0.6,
            s=50,  # size
            edgecolor='black',
            linewidth=0.5
        )
    
    # Adăugăm o linie de trend (regresie liniară)
    # Calculăm coeficienții pentru toate datele
    z = np.polyfit(tips['total_bill'], tips['tip'], 1)
    p = np.poly1d(z)
    ax1.plot(
        tips['total_bill'].sort_values(),
        p(tips['total_bill'].sort_values()),
        color='black',
        linestyle='--',
        linewidth=2,
        label=f'Trend: tip = {z[0]:.2f}×bill + {z[1]:.2f}'
    )
    
    ax1.set_title('Relația dintre factură și bacșiș', fontsize=12)
    ax1.set_xlabel('Total factură ($)')
    ax1.set_ylabel('Bacșiș ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # === Subplot 2: Boxplot distribuția total_bill per day ===
    print("2. Generare boxplot (total_bill per day)...")
    ax2 = axes[0, 1]
    
    ordine_zi = ['Thur', 'Fri', 'Sat', 'Sun']
    sns.boxplot(
        data=tips,
        x='day',
        y='total_bill',
        order=ordine_zi,
        palette='Set2',
        ax=ax2
    )
    
    ax2.set_title('Distribuția facturilor pe zile', fontsize=12)
    ax2.set_xlabel('Zi')
    ax2.set_ylabel('Total factură ($)')
    
    # Adăugăm media pe fiecare zi
    means = tips.groupby('day')['total_bill'].mean().reindex(ordine_zi)
    for i, (zi, mean_val) in enumerate(means.items()):
        ax2.text(i, mean_val + 1, f'μ={mean_val:.1f}$', 
                ha='center', va='bottom', fontweight='bold')
    
    # === Subplot 3: Histogramă distribuția tip, cu hue='time' și KDE ===
    print("3. Generare histogramă (distribuția bacșișului)...")
    ax3 = axes[1, 0]
    
    sns.histplot(
        data=tips,
        x='tip',
        hue='time',
        kde=True,
        bins=20,
        alpha=0.6,
        palette={'Lunch': '#2ecc71', 'Dinner': '#9b59b6'},
        ax=ax3
    )
    
    ax3.set_title('Distribuția bacșișului: Lunch vs Dinner', fontsize=12)
    ax3.set_xlabel('Bacșiș ($)')
    ax3.set_ylabel('Frecvență')
    
    # Adăugăm liniile pentru medii
    mean_lunch = tips[tips['time'] == 'Lunch']['tip'].mean()
    mean_dinner = tips[tips['time'] == 'Dinner']['tip'].mean()
    
    ax3.axvline(mean_lunch, color='#2ecc71', linestyle='--', linewidth=2, 
                label=f'Lunch μ={mean_lunch:.2f}$')
    ax3.axvline(mean_dinner, color='#9b59b6', linestyle='--', linewidth=2,
                label=f'Dinner μ={mean_dinner:.2f}$')
    
    ax3.legend()
    
    # === Subplot 4: Barplot bacșișul mediu per day ===
    print("4. Generare barplot (bacșiș mediu per day)...")
    ax4 = axes[1, 1]
    
    # Calculăm mediile și intervalele de încredere manual pentru a le afișa
    tip_stats = tips.groupby('day')['tip'].agg(['mean', 'sem', 'count']).reindex(ordine_zi)
    tip_stats['ci'] = 1.96 * tip_stats['sem']  # 95% confidence interval
    
    # Barplot cu Seaborn (include automat error bars)
    sns.barplot(
        data=tips,
        x='day',
        y='tip',
        order=ordine_zi,
        palette='Blues_d',
        errorbar='ci',  # 95% confidence interval
        ax=ax4
    )
    
    ax4.set_title('Bacșișul mediu pe zile (cu 95% CI)', fontsize=12)
    ax4.set_xlabel('Zi')
    ax4.set_ylabel('Bacșiș mediu ($)')
    
    # Adăugăm valorile exacte deasupra barelor
    for i, (zi, row) in enumerate(tip_stats.iterrows()):
        ax4.text(i, row['mean'] + 0.1, f'{row["mean"]:.2f}$', 
                ha='center', va='bottom', fontweight='bold')
    
    # Ajustăm layout-ul
    plt.tight_layout()
    
    # Salvăm figura
    nume_fisier = 'dashboard_tips.png'
    plt.savefig(nume_fisier, dpi=150, bbox_inches='tight')
    print(f"\nDashboard salvat în: {nume_fisier}")
    
    # Afișăm
    plt.show()
    
    return nume_fisier

def afiseaza_statistici():
    """
    Afișează statistici suplimentare pentru dashboard.
    """
    print("\n" + "="*70)
    print("STATISTICI SUPLEMENTARE")
    print("="*70)
    
    tips = sns.load_dataset('tips')
    
    # Statistici generale
    print(f"\n1. Statistici generale:")
    print(f"   - Număr total mese: {len(tips)}")
    print(f"   - Bacșiș mediu: ${tips['tip'].mean():.2f}")
    print(f"   - Factură medie: ${tips['total_bill'].mean():.2f}")
    print(f"   - Procent mediu bacșiș: {(tips['tip']/tips['total_bill']*100).mean():.1f}%")
    
    # Statistici pe sexe
    print(f"\n2. Statistici pe sexe:")
    for sex in ['Male', 'Female']:
        subset = tips[tips['sex'] == sex]
        print(f"   {sex}:")
        print(f"     - Număr mese: {len(subset)}")
        print(f"     - Bacșiș mediu: ${subset['tip'].mean():.2f}")
        print(f"     - Factură medie: ${subset['total_bill'].mean():.2f}")
    
    # Statistici pe timp
    print(f"\n3. Statistici pe timp:")
    for time in ['Lunch', 'Dinner']:
        subset = tips[tips['time'] == time]
        print(f"   {time}:")
        print(f"     - Număr mese: {len(subset)}")
        print(f"     - Bacșiș mediu: ${subset['tip'].mean():.2f}")
        print(f"     - Factură medie: ${subset['total_bill'].mean():.2f}")

def main():
    """
    Funcția principală.
    """
    configureaza_stil()
    fisier = creaza_dashboard()
    afiseaza_statistici()
    
    print("\n" + "="*70)
    print(f"TEMA C FINALIZATĂ CU SUCCES!")
    print(f"Dashboard salvat ca: {fisier}")
    print("="*70)

if __name__ == "__main__":
    main()