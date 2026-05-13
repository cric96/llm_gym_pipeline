# =============================================================================
# 02_llm_classifier.py — Classificazione LLM delle prescrizioni ginecologiche
# =============================================================================
# Per ogni riga del dataset pulito, invia il quesito diagnostico a un LLM
# e si ottiene: macrocategoria clinica + priorità suggerita dal protocollo.
#
# Condizioni sperimentali (impostare in config.py):
#   A — solo protocollo regionale
#   B — protocollo + regole foglio Excel
#   C — protocollo + regole foglio Excel + esempi few-shot
#
# Output: data/results/condizione_{CONDIZIONE}/classificazioni_{CONDIZIONE}.csv


import json
import re
import sys
import time
from pathlib import Path
from typing import Optional, Dict, Any
 
import pandas as pd
from tqdm import tqdm
 
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
 
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    DATA_PROCESSED, RESULTS_DIR, CONDIZIONE, PROVIDER,
    GROQ_MODEL, GEMINI_MODEL, GEMINI_BASE_URL,
    USE_BATCH, MAX_CONCURRENCY,
    API_DELAY, MAX_RETRIES, TEMPERATURE, MAX_TOKENS,
    PRIORITY_ORDER, DISTANZA_CRITICA, SAMPLE_SIZE, RANDOM_SEED
)
 
from dotenv import load_dotenv
load_dotenv()
 
# =============================================================================
# Schema di Output (Pydantic)
# =============================================================================
 
class ClassificationResult(BaseModel):
    categoria: str = Field(
        default="altro clinico/non specificato",
        description="La macrocategoria clinica prevalente (stringa descrittiva)"
    )
    priorita_suggerita: str = Field(
        default="ND",
        description="La priorità raccomandata dal protocollo (U, B, D, P, PS, o ND)"
    )
    motivazione: str = Field(
        default="",
        description="Spiegazione sintetica in 1-2 frasi"
    )
 
# =============================================================================
# Costanti cliniche
# =============================================================================
 
PRIORITA_VALIDE = {"U", "B", "D", "P", "PS", "ND"}
# ND = Non Determinabile (quesito troppo vago o assente)
# PS = il modello ritiene che il caso richieda invio al Pronto Soccorso
 
# =============================================================================
# Testi per i prompt
# =============================================================================
 
PROTOCOLLO_TESTO = """
PROTOCOLLO REGIONALE EMILIA-ROMAGNA — Prima Visita Ginecologica (DM 89.26.1)
 
INVIO PS (Pronto Soccorso):
  - Dolore pelvico acuto
  - Menometrorragie gravi (molto più di una normale perdita mestruale)
  - Sospetto abuso sessuale
 
PRIORITÀ U — Urgente (entro 72 ore):
  - Ascesso della ghiandola di Bartolini
  - Ascite da probabile patologia ginecologica
 
PRIORITÀ B — Breve (entro 10 giorni):
  - Vaginiti persistenti resistenti a terapia (dopo test microbiologico)
  - Pap Test positivo (se non afferente al percorso screening)
  - Perdite ematiche atipiche (escluse menometrorragie gravi) in menopausa
  - Sospetta neoplasia ginecologica
 
PRIORITÀ D — Differibile (entro 30 giorni):
  - Cisti ovarica ≥ 3 cm
  - Dolore pelvico cronico (inclusa sospetta endometriosi)
  - Fibromi uterini sintomatici
  - Irregolarità mestruale non in perimenopausa
  - Dolore vulvare
  - Altre condizioni cliniche non altrimenti specificate
 
PRIORITÀ P — Programmabile (entro 120 giorni):
  - Amenorrea con test di gravidanza negativo
  - Sospetta sindrome dell'ovaio policistico (PCOS)
  - Menopausa sintomatica
  - Sterilità/infertilità di coppia
  - Incontinenza urinaria
  - Prolasso utero-vaginale
  - Altre condizioni cliniche non altrimenti specificate
 
NOTA: La visita ginecologica NON è indicata come screening in donne asintomatiche.
In caso di contraccezione, indirizzare al consultorio (nessuna priorità SSN).
""".strip()
 
REGOLE_EXCEL = """
REGOLE PER LA CLASSIFICAZIONE DEI QUESITI DIAGNOSTICI:
 
Obiettivo:
  1. Creare macrocategorie a partire dai quesiti clinici e dalle indicazioni del protocollo regionale
  2. Associare ogni quesito clinico a una macrocategoria
  3. Valutare la coerenza tra prescrizione e protocollo regionale
 
Regole generali:
  - Considera il contenuto clinico principale
  - Utilizza parole chiave anche abbreviate o con errori ortografici
  - Assegna UNA sola categoria prevalente
  - Se presenti più condizioni cliniche rilevanti → assegna "fattori multipli"
  - Se il quesito è vago o non specifico → assegna "altro clinico/non specificato"
  - Se il quesito è assente → assegna "quesito assente"
 
Parole chiave speciali:
  - controllo, ctr, follow up, fu, accertamenti → "controllo/follow up"
  - 617 (codice ICD) → "endometriosi"
 
Sinonimi e abbreviazioni:
  - menorragia, metrorragia, spotting → sanguinamento uterino anomalo
  - ciclo irreg, amenorrea, oligomenorrea → disturbi del ciclo mestruale
  - dol pelv, algie pelviche → dolore pelvico
  - cisti, formazione annessiale → patologia annessiale
  - fibroma, mioma → patologia uterina benigna
  - hpv, pap test anomalo, ascus, lsil → screening / patologia cervicale
  - gravid, gestaz → gravidanza
  - infertilità, sterilità → infertilità/sterilità
  - perdite vaginali, leucorrea → infezioni / disturbi vaginali
  - dismenorrea → dolore mestruale
  - endometriosi sospetta → endometriosi
  - prolasso, incontinenza → disturbi del pavimento pelvico
""".strip()
 
# =============================================================================
# Prompt Templates — LangChain
# =============================================================================
 
def get_chain(condizione: str):
    """
    Inizializza la chain di LangChain (Prompt + Modello + Parser).
    """
    if PROVIDER == "groq":
        model = ChatGroq(
            model=GROQ_MODEL,
            temperature=TEMPERATURE,
            max_retries=MAX_RETRIES,
            max_tokens=MAX_TOKENS
        )
    elif PROVIDER == "gemini":
        # Google AI Studio endpoint compatibile OpenAI
        import os
        api_key = os.getenv("GOOGLE_API_KEY")
        model = ChatOpenAI(
            model=GEMINI_MODEL,
            openai_api_key=api_key,
            openai_api_base=GEMINI_BASE_URL,
            temperature=TEMPERATURE,
            max_retries=MAX_RETRIES,
            max_tokens=MAX_TOKENS
        )
    else:
        raise ValueError(f"Provider '{PROVIDER}' non supportato.")
    
    parser = PydanticOutputParser(pydantic_object=ClassificationResult)
    format_instructions = parser.get_format_instructions()
 
    if condizione == "A":
        system_template = f"{PROTOCOLLO_TESTO}\n\n" \
                         "Sei un assistente clinico. Analizza il quesito.\n" \
                         "Basandoti sul protocollo, genera un JSON completo.\n" \
                         "IMPORTANTE: Non troncare la risposta e chiudi sempre il JSON.\n\n" \
                         "{format_instructions}"
    elif condizione == "B":
        system_template = f"{PROTOCOLLO_TESTO}\n\n---\n{REGOLE_EXCEL}\n\n" \
                         "Sei un assistente clinico. Analizza il quesito.\n" \
                         "Usa le regole fornite. Genera un JSON completo.\n" \
                         "IMPORTANTE: Non troncare la risposta e chiudi sempre il JSON.\n\n" \
                         "{format_instructions}"
    else:  # Condizione C
        esempi = """
        ESEMPI:
        Quesito: "perdite ematiche in menopausa"
        {{"categoria": "sanguinamento uterino anomalo", "priorita_suggerita": "B", "motivazione": "Perdite ematiche atipiche in menopausa rientrano nella priorità B per il rischio di patologia endometriale."}}
 
        Quesito: "cisti ovarica dx 4 cm"
        {{"categoria": "patologia annessiale", "priorita_suggerita": "D", "motivazione": "Cisti ovarica ≥ 3 cm richiede visita differibile entro 30 giorni secondo il protocollo."}}
 
        Quesito: "controllo ginecologico"
        {{"categoria": "controllo/follow up", "priorita_suggerita": "ND", "motivazione": "Controllo generico in donna asintomatica non è indicazione alla visita SSN secondo il protocollo."}}
 
        Quesito: "dolore pelvico e irregolarità mestruale"
        {{"categoria": "fattori multipli", "priorita_suggerita": "D", "motivazione": "Presenza di due condizioni (dolore pelvico cronico e irregolarità mestruale), entrambe con priorità D."}}
 
        Quesito: ""
        {{"categoria": "quesito assente", "priorita_suggerita": "ND", "motivazione": "Nessun quesito diagnostico fornito."}}
        """.strip()
        
        system_template = f"{PROTOCOLLO_TESTO}\n\n---\n{REGOLE_EXCEL}\n\n---\n{esempi}\n\n" \
                         "Sei un assistente clinico esperto. Il tuo compito è analizzare il quesito diagnostico fornito.\n" \
                         "Usa rigorosamente il protocollo, le regole e gli esempi sopra per determinare categoria e priorità.\n" \
                         "Genera un JSON completo seguendo queste istruzioni:\n\n" \
                         "{format_instructions}"
 
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_template),
        ("human", "Analizza questo quesito: \"{quesito}\"")
    ]).partial(format_instructions=format_instructions)
 
    return prompt | model | parser
 
# =============================================================================
# Calcolo distanza priorità e match
# =============================================================================
 
def calcola_distanza(p_medico: str, p_suggerita: str) -> Optional[int]:
    """
    Distanza tra due priorità (U=0, B=1, D=2, P=3).
    Restituisce None se una delle due è PS o ND (non comparabile).
    """
    if p_medico in ("PS", "ND") or p_suggerita in ("PS", "ND"):
        return None
    try:
        return abs(PRIORITY_ORDER[p_medico] - PRIORITY_ORDER[p_suggerita])
    except KeyError:
        return None
 
 
def classifica_match(distanza: Optional[int]) -> str:
    """
    Restituisce una etichetta in base alla distanza tra priorità:
      match          — priorità identiche
      vicino         — distanza 1 (accettabile)
      errore         — distanza 2 (clinicamente rilevante)
      errore_critico — distanza >= DISTANZA_CRITICA
      non_valutabile — PS, ND, o dati mancanti
    """
    if distanza is None:
        return "non_valutabile"
    if distanza == 0:
        return "match"
    if distanza == 1:
        return "vicino"
    if distanza >= DISTANZA_CRITICA:
        return "errore_critico"
    return "errore"
 
# =============================================================================
# Helper per classificazione
# =============================================================================

def q_clean_is_valid(quesito: str) -> bool:
    return bool(quesito and len(quesito.strip()) > 0)

def empty_quesito_res() -> dict:
    return {
        "categoria_llm": "quesito assente",
        "priorita_suggerita": "ND",
        "motivazione": "Quesito vuoto.",
        "parse_ok": True,
    }

def error_res(msg: str) -> dict:
    return {
        "categoria_llm": "errore clinico",
        "priorita_suggerita": "ND",
        "motivazione": msg,
        "parse_ok": False,
    }

def process_single_quesito(chain, quesito: str, idx: int) -> dict:
    try:
        response: ClassificationResult = chain.invoke({"quesito": quesito})
        return {
            "categoria_llm": response.categoria,
            "priorita_suggerita": response.priorita_suggerita.upper(),
            "motivazione": response.motivazione,
            "parse_ok": True,
        }
    except Exception as e:
        print(f"\n  Errore alla riga {idx}: {e}")
        return error_res(f"Errore durante la classificazione: {str(e)}")

# =============================================================================
# Pipeline principale
# =============================================================================
 
def run_classification() -> pd.DataFrame:
    """
    Esegue la classificazione LLM su tutto il dataset (o campione).
    Salva il CSV dei risultati e restituisce il DataFrame.
    """
    print("=" * 60)
    print(f"CLASSIFICAZIONE LLM (LangChain) — Condizione {CONDIZIONE}")
    print(f"Provider: {PROVIDER}")
    print(f"Modello: {GROQ_MODEL if PROVIDER == 'groq' else GEMINI_MODEL}")
    print("=" * 60)
 
    # 1. Lettura dataset preprocessato
    if not DATA_PROCESSED.exists():
        raise FileNotFoundError(
            f"Dataset pulito non trovato: {DATA_PROCESSED}\n"
            "Esegui prima: python preprocessing.py"
        )
    df = pd.read_csv(DATA_PROCESSED, encoding="utf-8")
    print(f"\n[1/4] Dataset caricato: {len(df)} righe")
 
    # 2. Campionamento opzionale
    if SAMPLE_SIZE is not None:
        df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"      Campione: {len(df)} righe (seed={RANDOM_SEED})")
 
    # 3. Inizializza Chain LangChain
    print(f"\n[2/4] Inizializzazione Chain LangChain ({PROVIDER.capitalize()})...")
    chain = get_chain(CONDIZIONE)
    print(f"      OK")
 
    # 4. Loop classificazione
    print(f"\n[3/4] Classificazione in corso (Batch: {USE_BATCH})...")
    risultati = []
 
    if not USE_BATCH:
        # Modalità sequenziale (classica)
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Condizione {CONDIZIONE}"):
            quesito = str(row.get("q_clean", "")).strip()
            if not q_clean_is_valid(quesito):
                res = empty_quesito_res()
            else:
                res = process_single_quesito(chain, quesito, idx)
                time.sleep(API_DELAY)
            risultati.append(res)
    else:
        # Modalità Batch (parallela via LangChain)
        quesiti_validi = []
        indices_validi = []
        
        # Prepariamo i dati separando i validi dai vuoti
        for idx, row in df.iterrows():
            quesito = str(row.get("q_clean", "")).strip()
            if not q_clean_is_valid(quesito):
                risultati.append((idx, empty_quesito_res()))
            else:
                quesiti_validi.append({"quesito": quesito})
                indices_validi.append(idx)
        
        if quesiti_validi:
            print(f"      Esecuzione batch di {len(quesiti_validi)} quesiti (concurrency={MAX_CONCURRENCY})...")
            # return_exceptions=True permette di gestire gli errori per singolo item
            batch_res = chain.batch(
                quesiti_validi, 
                config={"max_concurrency": MAX_CONCURRENCY},
                return_exceptions=True
            )
            
            for idx, response in zip(indices_validi, batch_res):
                if isinstance(response, Exception):
                    print(f"      Errore riga {idx}: {response}")
                    risultati.append((idx, error_res(f"Errore Parsing/LLM: {str(response)}")))
                else:
                    risultati.append((idx, {
                        "categoria_llm": response.categoria,
                        "priorita_suggerita": response.priorita_suggerita.upper(),
                        "motivazione": response.motivazione,
                        "parse_ok": True,
                    }))
        
        # Riordiniamo i risultati per indice originale
        risultati.sort(key=lambda x: x[0])
        risultati = [r[1] for r in risultati]

    # 5. Costruisci DataFrame risultati
    df_res = pd.concat(
        [df.reset_index(drop=True), pd.DataFrame(risultati).reset_index(drop=True)],
        axis=1
    )
 
    # 6. Confronto priorità
    print(f"\n[4/4] Calcolo confronto priorità...")
    df_res["distanza"] = df_res.apply(
        lambda r: calcola_distanza(str(r["PRIORITA"]), r["priorita_suggerita"]), axis=1
    )
    df_res["match_label"] = df_res["distanza"].apply(classifica_match)
 
    # 7. Salvataggio
    output_dir = RESULTS_DIR / f"condizione_{CONDIZIONE}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"classificazioni_{CONDIZIONE}.csv"
    df_res.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n✓ Risultati salvati in: {output_path}")
 
    # 8. Statistiche rapide
    n_tot = len(df_res)
    n_ok = df_res["parse_ok"].sum()
    print(f"\nParsing riuscito: {n_ok}/{n_tot} ({n_ok/n_tot*100:.1f}%)")
    print("\nDistribuzione match:")
    print(df_res["match_label"].value_counts().to_string())
 
    return df_res
 
# =============================================================================
# Entry point
# =============================================================================
 
if __name__ == "__main__":
    df_out = run_classification()
 
    print("\nAnteprima output:")
    cols = ["PRIORITA", "q_clean", "categoria_llm", "priorita_suggerita", "distanza", "match_label"]
    cols_presenti = [c for c in cols if c in df_out.columns]
    print(df_out[cols_presenti].head(10).to_string())