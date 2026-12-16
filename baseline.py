# baseline non ordinata, uso e confronto Apriori e FP-Growth(mlxtend)
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

# 1 passo Apriori->item con supporto>=min_support sono frequenti
# counter conta in quanti carrelli compare ogni item, dividendo per n ottengo il supporto relativo
def frequent_items(transactions: pd.Series, min_support: float) -> pd.Series:
    counts = Counter(item for basket in transactions for item in basket)
    n = len(transactions)
    s = pd.Series(counts, dtype="float64") / n
    return s[s >= min_support].sort_values(ascending=False)

# creo una matrice booleana basket X item utilizzando solo gli item risultati frequenti(anti-monotonicità del supporto)
# NOTA-> tengo anche le righe vuote così il supporto relativo è calcolato sempre sullo stesso numero di basket
def encode(transactions: pd.Series, items: pd.Index | list) -> pd.DataFrame:
    keep = set(items)
    filtered = [[i for i in basket if i in keep] for basket in transactions]
    te = TransactionEncoder()
    X = te.fit(filtered).transform(filtered)
    return pd.DataFrame(X, columns=te.columns_, index=transactions.index)

# eseguirò per repeats volte, restituendo risultato e mediana del tempo impiegato in secondi
def timed(fn, *args, repeats: int = 3, **kwargs):
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))

# eseguo per ogni soglia restituendo (riepilogo,{soglia:itemset frequenti in FP-growth})
def run_baseline(transactions: pd.Series, thresholds, min_conf: float = 0.15, repeats: int = 3):
    records, results = [], {}
    for s in thresholds:
        t0 = time.perf_counter()
        items = frequent_items(transactions, s)
        basket_df = encode(transactions, items.index)
        # tempo di prefiltro + encoding, misurato una volta e separato dal mining
        t_prep = time.perf_counter() - t0

        # NOTA->senza low_memory=True mlxtend utilizza un array bool di dim carrelli x candidati x k(non sta in memoria a soglie basse)
        ap, t_ap = timed(apriori, basket_df, min_support=s, use_colnames=True, low_memory=True, repeats=repeats)
        fp, t_fp = timed(fpgrowth, basket_df, min_support=s, use_colnames=True, repeats=repeats)

        rules = association_rules(fp, metric="confidence", min_threshold=min_conf) if len(fp) else pd.DataFrame()
        lengths = fp["itemsets"].apply(len) if len(fp) else pd.Series(dtype=int)

        records.append(
            {
                "min_support": s,
                "carrelli_min": int(np.ceil(s * len(transactions))),
                "item_frequenti": len(items),
                "itemsets": len(fp),
                **{f"k={k}": int((lengths == k).sum()) for k in range(1, 5)},
                f"regole(conf>={min_conf})": len(rules),
                # controllo di correttezza, i due algoritmi devono trovare esattamente gli stessi itemset
                "stessi_itemset": set(ap["itemsets"]) == set(fp["itemsets"]),
                "t_prep_s": round(t_prep, 3),
                "t_apriori_s": round(t_ap, 3),
                "t_fpgrowth_s": round(t_fp, 3),
            }
        )
        results[s] = fp
    return pd.DataFrame(records), results

# metriche->supporto,confidenza,interesse e lift
def rules_with_metrics(itemsets: pd.DataFrame, min_conf: float, names: pd.Series | None = None) -> pd.DataFrame:
    r = association_rules(itemsets, metric="confidence", min_threshold=min_conf)
    r["interest"] = r["confidence"] - r["consequent support"]
    cols = ["antecedents", "consequents", "support", "confidence", "interest", "lift"]
    r = r[cols].sort_values("lift", ascending=False).reset_index(drop=True)
    if names is not None:
        fmt = lambda fs: ", ".join(str(names.get(i, i)) for i in sorted(fs))
        r["antecedents"] = r["antecedents"].map(fmt)
        r["consequents"] = r["consequents"].map(fmt)
    return r