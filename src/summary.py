# numeri chiave della variante order-aware per una configurazione (campione, soglia, finestra k)
# utilizzato dal notebook 05 per due controlli: 
# robustezza->un altro campione di utenti dà gli stessi risultati?
# sensibilità->cosa cambia con la soglia e con k? 
# riusa le funzioni order_pairs.py del notebook 03

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd

from src.apriori import ItemsetModel, apriori, as_itemsets
from src.order_pairs import (distance_histogram, item_positions, pair_distances,
                             proximity_by_category, proximity_curve, suggested_window, window_table)

# una riga per ogni k con i numeri chiave della configurazione
# le coppie ordinate frequenti si ricavano dalle distanze(window_table)
# il notebook 03 ha già verificato che coincidono con quelle del motore Apriori, basta un solo mining(le coppie non ordinate)
def order_key_numbers(df: pd.DataFrame, transactions: pd.Series, info: pd.DataFrame,
                      min_support: float, ks=(1, 2, 3)) -> pd.DataFrame:
    n = len(transactions)
    item_counts = pd.Series(Counter(i for b in transactions for i in b))
    pats, _ = apriori(transactions, min_support, model=ItemsetModel(), max_len=2)
    pairs = list(pats.loc[pats["length"] == 2, "pattern"])
    events = pair_distances(transactions, pairs)

    hist = distance_histogram(events)
    k_star = suggested_window(hist)
    curve = proximity_curve(events, ks).set_index("k")
    by_cat = proximity_by_category(events, info, ks).set_index(["categoria", "k"])

    tinf = window_table(events, None, item_counts, n)
    pos = item_positions(df)
    sig = tinf[tinf["z"] > 3]
    # quota di coppie direzionali in cui il primo prodotto ha già di suo una posizione media minore del secondo
    explained = (sig["x"].map(pos["pos_media"]) < sig["y"].map(pos["pos_media"])).mean()
    freq_items = pos[pos["carrelli"] >= min_support * n]
    rho = freq_items["pos_media"].corr(freq_items["quota_riordini"], method="spearman")
    # i valori calcolati sopra non dipendono da k(o li contengono già tutti), qui si aggiunge solo window_table per quella finestra
    rows = []
    for k in ks:
        tk = window_table(events, k, item_counts, n)
        rows.append({
            "min_support": min_support, "k": k, "carrelli": n,
            "coppie_non_ordinate": len(pairs),
            "coppie_ordinate_freq": int((tk["count"] / n >= min_support).sum()),
            "k_suggerito": k_star,
            "lift_prox": curve.loc[k, "lift_prossimita"],
            **{f"lift_prox_{c.replace(' ', '_')}": by_cat.loc[(c, k), "lift_prossimita"]
               for c in ["stessa corsia", "stesso reparto", "reparti diversi"] if (c, k) in by_cat.index},
            "coppie_direzionali_z3": len(sig),
            "quota_spiegata_da_posizioni": explained,
            "spearman_pos_riordini": rho,
        })
    return pd.DataFrame(rows)

# misure per la scalabilità->nel notebook 06 applichiamo il nostro Apriori sul dataset completo
# memoria occupata in questo momento dal processo Python in MB(None se psutil manca)
# RSS è la memoria "residente" di tutto il processo, dati caricati e algoritmo
def rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1e6

# esegue apriori e restituisce(pattern, misure)->secondi, carrelli, conteggi livello 1 e 2, RSS
def measured_apriori(transactions, min_support: float, model=None, max_len: int | None = None):
    t0 = time.perf_counter()
    patterns, stats = apriori(transactions, min_support, model=model, max_len=max_len)
    seconds = time.perf_counter() - t0
    by_k = stats.set_index("k")
    row = {
        "carrelli": len(transactions),
        "min_support": min_support,
        "secondi": seconds,
        "pattern": len(patterns),
        "item_frequenti": int(by_k.loc[1, "frequent"]),
        "candidati_k2": int(by_k.loc[2, "candidates"]) if 2 in by_k.index else 0,
        "coppie_frequenti": int(by_k.loc[2, "frequent"]) if 2 in by_k.index else 0,
        "rss_mb": rss_mb(),
    }
    return patterns, row

# confronta due risultati di apriori(campione e dataset completo)
# restituisce un riassunto e una tabella:
# il riassunto dice quanti itemset sono in comune, la similarità di Jaccard tra i due insiemi e quanto differiscono i supporti di quelli comuni
# la tabella ha una riga per itemset con i due supporti(NaN dove manca).
def compare_itemsets(a: pd.DataFrame, b: pd.DataFrame, names=("campione", "completo")):
    sa, sb = as_itemsets(a), as_itemsets(b)
    common = sa.keys() & sb.keys()
    diff = np.array([abs(sa[k] - sb[k]) for k in common]) if common else np.array([np.nan])
    rel = np.array([abs(sa[k] - sb[k]) / sb[k] for k in common]) if common else np.array([np.nan])
    union = sa.keys() | sb.keys()
    summary = {
        f"itemset_{names[0]}": len(sa), f"itemset_{names[1]}": len(sb), "in_comune": len(common),
        f"solo_{names[0]}": len(sa.keys() - sb.keys()), f"solo_{names[1]}": len(sb.keys() - sa.keys()),
        "jaccard": len(common) / len(union) if union else np.nan,
        "diff_supporto_media": float(np.mean(diff)), "diff_supporto_max": float(np.max(diff)),
        "diff_relativa_media": float(np.mean(rel)),
    }
    table = pd.DataFrame({"itemset": list(union)})
    table[f"supp_{names[0]}"] = table["itemset"].map(sa)
    table[f"supp_{names[1]}"] = table["itemset"].map(sb)
    return summary, table