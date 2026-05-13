import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configurazione percorsi
BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "data" / "results"
OUTPUT_IMG = RESULTS_DIR / "confronto_condizioni.png"

def load_data():
    data = []
    conditions = ["A", "B", "C"]
    
    for cond in conditions:
        path = RESULTS_DIR / f"condizione_{cond}" / f"classificazioni_{cond}.csv"
        if path.exists():
            df = pd.read_csv(path)
            # Conta le frequenze dei match_label
            counts = df["match_label"].value_counts(normalize=True) * 100
            for label, val in counts.items():
                data.append({
                    "Condizione": f"Condizione {cond}",
                    "Esito": label,
                    "Percentuale": val
                })
        else:
            print(f"Attenzione: File non trovato per {cond} in {path}")
            
    return pd.DataFrame(data)

def create_plot(df):
    if df.empty:
        print("Nessun dato da visualizzare.")
        return

    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")
    
    # Ordine desiderato per l'asse X
    order = ["match", "vicino", "errore_critico", "non_valutabile"]
    
    palette = {
        "match": "#2ecc71",          # Verde
        "vicino": "#f1c40f",         # Giallo
        "errore_critico": "#e74c3c", # Rosso
        "non_valutabile": "#95a5a6"  # Grigio
    }
    
    # Filtriamo l'ordine in base a quello che c'è nei dati
    present_order = [o for o in order if o in df["Esito"].unique()]

    ax = sns.barplot(
        data=df, 
        x="Esito", 
        y="Percentuale", 
        hue="Condizione",
        order=present_order,
        palette="muted"
    )
    
    plt.title("Confronto Accuratezza tra Condizioni Sperimentali", fontsize=16, pad=20)
    plt.ylabel("Percentuale (%)", fontsize=12)
    plt.xlabel("Esito del Match (LLM vs Medico)", fontsize=12)
    plt.ylim(0, 100)
    
    # Aggiunge etichette sulle barre
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.1f}%', 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha = 'center', va = 'center', 
                   xytext = (0, 9), 
                   textcoords = 'offset points',
                   fontsize=10)

    plt.legend(title="Esperimento", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    # Salvataggio
    plt.savefig(OUTPUT_IMG)
    print(f"Grafico salvato in: {OUTPUT_IMG}")
    plt.show()

if __name__ == "__main__":
    df = load_data()
    create_plot(df)
