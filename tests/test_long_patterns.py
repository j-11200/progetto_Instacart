# test per pattern di 3 o più prodotti
from collections import Counter
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import pytest

from src.apriori import (AnchoredWindowModel, ChainedWindowModel, apriori, check_antimonotonicity,
                         count_patterns)
from src.order_pairs import anchored_table, p_anchor_set, shuffle_baskets

CART = ["pasta", "salsa", "formaggio"]

# carrelli casuali ordinati e senza doppioni, solo 15 item così i pattern lunghi sono più frequenti
def random_ordered_db(n_baskets=400, n_items=15, seed=0):
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, n_items + 1)
    p /= p.sum()
    return [list(dict.fromkeys(rng.choice(n_items, rng.integers(2, 10), p=p).tolist())) for _ in range(n_baskets)]

# soluzione brute-force per tutti i carrelli->sotto-sequenze con passi<=window
def brute_force_chained(db, window, min_support, max_len):
    counts = Counter()
    for basket in db:
        found = set()
        for r in range(1, max_len + 1):
            for idx in combinations(range(len(basket)), r):
                if window is None or all(b - a <= window for a, b in zip(idx, idx[1:])):
                    found.add(tuple(basket[i] for i in idx))
        counts.update(found)
    n = len(db)
    return {p: c for p, c in counts.items() if c / n >= min_support}

# controesempio-> rimuovendo un elemento in mezzo il sotto-pattern può sparire
# con k=1 c'è <pasta,salsa,formaggio> ma non <pasta,formaggio>(distanza 2)
def test_counterexample_middle_removal():
    m = ChainedWindowModel(1)
    assert ("pasta", "salsa", "formaggio") in set(m.patterns_in(CART, 3, set(CART)))
    assert ("pasta", "formaggio") not in set(m.patterns_in(CART, 2, set(CART)))

# prune="all" controlla tutti i sotto-pattern come per gli itemset e scarta la tripla perchè <pasta,formaggio> non è frequente
# prune="safe" (solo prefisso e suffisso) la tiene
def test_wrong_pruning_loses_patterns():
    db = [CART] * 10 + [["pane", "latte"]] * 5
    safe, _ = apriori(db, 0.5, model=ChainedWindowModel(1, prune="safe"))
    wrong, _ = apriori(db, 0.5, model=ChainedWindowModel(1, prune="all"))
    assert ("pasta", "salsa", "formaggio") in set(safe["pattern"])
    assert ("pasta", "salsa", "formaggio") not in set(wrong["pattern"])

# con finestra ancorata ogni sotto-pattern garantito(che tiene l'ancora) compare in almeno tanti carrelli quanti il pattern intero
def test_anchored_window_keeps_full_antimonotonicity():
    db = random_ordered_db(seed=7)
    model = AnchoredWindowModel(2)
    pats, _ = apriori(db, 0.01, model=model, max_len=4)
    check = check_antimonotonicity(db, model, pats)
    assert len(check) > 0
    assert not check.loc[check["garantito"], "violazione"].any()

# finestra a catena->nessuna violazione su prefisso e suffisso(garantiti)
# togliendo l'elemento in mezzo(non garantito) avremo almeno una violazione
def test_chained_violations_only_on_non_guaranteed():
    db = random_ordered_db(seed=8) + [CART] * 30
    model = ChainedWindowModel(1)
    pats, _ = apriori(db, 0.01, model=model, max_len=3)
    check = check_antimonotonicity(db, model, pats)
    assert not check.loc[check["garantito"], "violazione"].any()
    assert check.loc[~check["garantito"], "violazione"].any()      # il controesempio c'è davvero

# il motore a catena deve dare gli stessi pattern e conteggi della forza bruta
@pytest.mark.parametrize("window", [1, 2, 3, None])
def test_chained_engine_matches_brute_force(window):
    db = random_ordered_db()
    pats, _ = apriori(db, 0.02, model=ChainedWindowModel(window), max_len=3)
    assert dict(zip(pats["pattern"], pats["count"])) == brute_force_chained(db, window, 0.02, 3)

# count_patterns, usata da check_antimonotonicity, deve ridare gli stessi conteggi del motore
def test_count_patterns_matches_engine():
    db = random_ordered_db(seed=2)
    model = AnchoredWindowModel(3)
    pats, _ = apriori(db, 0.02, model=model, max_len=3)
    counted = count_patterns(db, model, pats["pattern"])
    assert counted == dict(zip(pats["pattern"], pats["count"]))

# modello nullo per ancora + insieme
@pytest.mark.parametrize("n", [3, 4, 6])
@pytest.mark.parametrize("k", [1, 2, 3, None])
def test_p_anchor_set_is_exact(n, k):
    # su tutte le permutazioni quante mettono i prodotti 1 e 2 entro k posizioni dopo il prodotto 0
    # la quota deve coincidere con p_anchor_set
    kk = n if k is None else k
    perms = list(permutations(range(n)))
    fav = sum(1 for p in perms if all(0 < p.index(b) - p.index(0) <= kk for b in (1, 2)))
    assert p_anchor_set(n, k, 2) == pytest.approx(fav / len(perms))

# anchored_table deve contare le triple ancorate esattamente come il motore
def test_anchored_table_counts_match_engine():
    db = random_ordered_db(seed=4)
    model = AnchoredWindowModel(2)
    pats, _ = apriori(db, 0.02, model=model, max_len=3)
    triples = pats[pats["length"] == 3]
    counts = pd.Series(Counter(i for b in db for i in b))
    t = anchored_table(db, triples["pattern"], 2, counts, len(db)).set_index("pattern")
    assert t["count"].to_dict() == dict(zip(triples["pattern"], triples["count"]))

# con l'ordine rimescolato le triple osservate devono essere circa quante le attese (rapporto ~ 1)
def test_anchored_table_shuffled_has_no_proximity():
    db = pd.Series(random_ordered_db(n_baskets=6000, n_items=8, seed=5))
    sh = shuffle_baskets(db, seed=6)
    triples = [(a,) + tuple(sorted(r)) for a in range(4) for r in combinations([x for x in range(4) if x != a], 2)]
    counts = pd.Series(Counter(i for b in sh for i in b))
    t = anchored_table(sh, triples, 2, counts, len(sh))
    observed, expected = t["count"].sum(), t["expected"].sum()
    assert observed / expected == pytest.approx(1.0, abs=0.05)

# order_key_numbers su ordini casuali->una riga per k, coppie frequenti che non diminuiscono con k, lift di prossimità ~ 1
def test_order_key_numbers_runs_and_is_consistent():
    from src.summary import order_key_numbers
    rng = np.random.default_rng(11)
    rows, oid = [], 0
    for _ in range(600):
        items = list(dict.fromkeys(rng.integers(0, 12, rng.integers(2, 9)).tolist()))
        for pos, it in enumerate(items, 1):
            rows.append((oid, it, pos, int(rng.random() < 0.5)))
        oid += 1
    df = pd.DataFrame(rows, columns=["order_id", "product_id", "add_to_cart_order", "reordered"])
    tx = df.groupby("order_id")["product_id"].agg(list)
    info = pd.DataFrame({"aisle_id": np.arange(12) % 3, "department_id": np.arange(12) % 2}, index=np.arange(12))
    out = order_key_numbers(df, tx, info, 0.05, ks=(1, 2))
    assert list(out["k"]) == [1, 2]
    assert (out["coppie_ordinate_freq"].diff().dropna() >= 0).all()   # cresce con k
    assert out["lift_prox"].between(0.8, 1.2).all()                   # ordine casuale, niente prossimità

# i prossimi due test riguardano funzioni usate nel notebook 06(dataset completo)
# measured_apriori e compare_itemsets(dataset completo)->misure coerenti e un risultato confrontato con sé stesso dà Jaccard 1
def test_measured_apriori_and_compare():
    from src.summary import compare_itemsets, measured_apriori
    db = random_ordered_db(n_baskets=500, seed=12)
    a, row = measured_apriori(db, 0.05)
    assert row["carrelli"] == 500 and row["pattern"] == len(a) and row["secondi"] >= 0
    b, _ = measured_apriori(db[:300], 0.05)
    summary, table = compare_itemsets(b, a)
    assert summary["in_comune"] + summary["solo_campione"] == len(b)
    assert 0 <= summary["jaccard"] <= 1
    same, _ = compare_itemsets(a, a)
    assert same["jaccard"] == 1.0 and same["diff_supporto_max"] == 0.0

# campionamento per utente: 2 utenti richiesti->2 utenti distinti
# con None restituisce lo stesso df senza copia
def test_subsample_users():
    from src.data import subsample_users
    df = pd.DataFrame({"user_id": [1, 1, 2, 3, 3, 4], "order_id": [10, 10, 20, 30, 31, 40]})
    sub = subsample_users(df, 2, seed=0)
    assert sub["user_id"].nunique() == 2
    assert subsample_users(df, None) is df
