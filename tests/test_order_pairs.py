# test per la finestra ancorata e per il modello nullo
from collections import Counter
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import pytest

from src.apriori import AnchoredWindowModel, ItemsetModel, apriori
from src.order_pairs import (item_positions, p_abs_distance, p_within, pair_category, pair_distances,
                             position_by_reorder, proximity_curve, shuffle_baskets, suggested_window,
                             window_table)

# carrello di esempio
CART = ["pasta", "salsa", "formaggio", "pane", "prosciutto", "coca"]

# carrelli casuali con item sbilanciati, senza doppioni
# dict.fromkeys toglie i duplicati mantenendo l'ordine(un set lo perderebbe)
def random_ordered_db(n_baskets=400, n_items=20, seed=0):
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, n_items + 1)
    p /= p.sum()
    return [list(dict.fromkeys(rng.choice(n_items, rng.integers(2, 10), p=p).tolist())) for _ in range(n_baskets)]

# per ogni ancora applico soluzione brute force, corretto per definizione
def brute_force_anchored(db, window, min_support, max_len):
    counts = Counter()
    for basket in db:
        found = set()
        for i, a in enumerate(basket):
            after = basket[i + 1:] if window is None else basket[i + 1:i + 1 + window]
            found.add((a,))
            for r in range(1, max_len):
                for rest in combinations(sorted(after), r):
                    found.add((a,) + rest)
        counts.update(found)
    n = len(db)
    return {p: c for p, c in counts.items() if c / n >= min_support}


# test del modello sul carrello di esempio
# finestra 1->solo le coppie di prodotti consecutivi
def test_window_1_is_next_item():
    pairs = list(AnchoredWindowModel(1).patterns_in(CART, 2, set(CART)))
    assert pairs == [("pasta", "salsa"), ("salsa", "formaggio"), ("formaggio", "pane"),
                     ("pane", "prosciutto"), ("prosciutto", "coca")]

# finestra 2->triple: ancora + 2 prodotti entro 2 posizioni
def test_window_2_triples_are_anchor_plus_set():
    triples = set(AnchoredWindowModel(2).patterns_in(CART, 3, set(CART)))
    assert ("pasta", "formaggio", "salsa") in triples        # dopo la pasta, entro 2-> salsa e formaggio
    assert ("pane", "coca", "prosciutto") in triples         # dopo il pane, entro 2-> prosciutto e coca
    assert ("pasta", "formaggio", "pane") not in triples     # il pane è a distanza 3 dalla pasta

# filtrare i prodotti non utili non deve cambiare le distanze
def test_positions_are_kept_when_filtering():
    # "salsa" non è utile, ma la distanza tra pasta e formaggio resta 2: con finestra 1 non si contano
    useful = {"pasta", "formaggio"}
    assert list(AnchoredWindowModel(1).patterns_in(CART, 2, useful)) == []
    assert list(AnchoredWindowModel(2).patterns_in(CART, 2, useful)) == [("pasta", "formaggio")]


# il motore con la finestra deve dare gli stessi pattern e conteggi della forza bruta
@pytest.mark.parametrize("window", [1, 2, 4, None])
def test_engine_matches_brute_force(window):
    db = random_ordered_db()
    patterns, _ = apriori(db, 0.02, model=AnchoredWindowModel(window), max_len=3)
    got = dict(zip(patterns["pattern"], patterns["count"]))
    assert got == brute_force_anchored(db, window, 0.02, max_len=3)

# senza limite-> count(A prima di B)+count(B prima di A) = count({A, B})
def test_unlimited_window_splits_unordered_pairs():
    db = random_ordered_db(seed=1)
    ordered, _ = apriori(db, 0.0, model=AnchoredWindowModel(None), max_len=2)
    unordered, _ = apriori(db, 0.0, model=ItemsetModel(), max_len=2)
    o = dict(zip(ordered["pattern"], ordered["count"]))
    pairs = unordered[unordered["length"] == 2]
    assert len(pairs) > 0
    for (a, b), c in zip(pairs["pattern"], pairs["count"]):
        assert o.get((a, b), 0) + o.get((b, a), 0) == c

# allargando la finestra nessun conteggio può diminuire->chi è entro k è anche entro k+1
def test_support_grows_with_window():
    db = random_ordered_db(seed=2)
    prev = {}
    for w in [1, 2, 3, 5, None]:
        p, _ = apriori(db, 0.0, model=AnchoredWindowModel(w), max_len=2)
        cur = dict(zip(p["pattern"], p["count"]))
        assert all(cur.get(k, 0) >= v for k, v in prev.items())
        prev = cur


# modello nullo
@pytest.mark.parametrize("n", [2, 3, 5, 6])
@pytest.mark.parametrize("k", [1, 2, 4, np.inf])
# conta su tutte le permutazioni di n prodotti quante hanno 1<= pos(B)-pos(A)<= k
def test_p_within_is_exact(n, k):
    perms = list(permutations(range(n)))
    fav = sum(1 for p in perms if 1 <= p.index(1) - p.index(0) <= k)
    assert p_within(n, k) == pytest.approx(fav / len(perms))

# le probabilità di tutte le distanze possibili (1..n-1) devono sommare a 1
def test_p_abs_distance_sums_to_one():
    n = 7
    assert sum(p_abs_distance(n, d) for d in range(1, n)) == pytest.approx(1.0)

# con l'ordine rimescolato, la quota di co-occorrenze(entro k) osservate deve coincidere con quella attesa dal modello nullo(lift di prossimità ~ 1)
def test_shuffled_baskets_have_no_proximity():
    db = pd.Series(random_ordered_db(n_baskets=4000, seed=3))
    pairs = [p for p in apriori(db, 0.02, max_len=2)[0]["pattern"] if len(p) == 2]
    ev = pair_distances(shuffle_baskets(db, seed=4), pairs)
    curve = proximity_curve(ev, [1, 2, 3, 5, None])
    assert np.allclose(curve["lift_prossimita"], 1.0, atol=0.06)

# se un item è sempre seguito da un altro il prox_lift a k=1 deve essere alto
# nei dati di prova salsa segue sempre pasta infatti il test pretende direction==1.0
def test_planted_pair_is_detected():
    rng = np.random.default_rng(5)
    db = []
    for _ in range(2000):
        others = [f"x{i}" for i in rng.choice(30, 6, replace=False)]
        if rng.random() < 0.3:
            i = int(rng.integers(0, 6))
            others[i:i] = ["pasta", "salsa"]
        db.append(others)
    db = pd.Series(db)
    ev = pair_distances(db, [("pasta", "salsa")])
    counts = pd.Series(Counter(i for b in db for i in b))
    t = window_table(ev, 1, counts, len(db)).set_index(["x", "y"])
    assert t.loc[("pasta", "salsa"), "prox_lift"] > 5
    assert t.loc[("salsa", "pasta"), "count"] == 0
    assert t.loc[("pasta", "salsa"), "direction"] == 1.0


# controlli aggiuntivi
def test_suggested_window():
    # i numeri veri di Instacart-> a distanza 3 il rapporto è 1,002 ma z è circa 0,8->l'eccesso non è significativo quindi la finestra si ferma a k = 2
    hist = pd.DataFrame({"distanza": [1, 2, 3, 4], "z": [109.0, 27.0, 0.8, -11.0]})
    assert suggested_window(hist) == 2
    assert suggested_window(hist.assign(z=[1.0, 5.0, 5.0, 5.0])) == 0
    assert suggested_window(hist.assign(z=[5.0] * 4)) == 4

# 100 e 101 stessa corsia, 100 e 102 stesso reparto ma corsia diversa, 100 e 103 reparti diversi
def test_pair_category():
    info = pd.DataFrame({"aisle_id": [1, 1, 2, 3], "department_id": [10, 10, 10, 20]}, index=[100, 101, 102, 103])
    cat = pair_category([100, 100, 100], [101, 102, 103], info)
    assert cat.tolist() == ["stessa corsia", "stesso reparto", "reparti diversi"]

# due ordini scritti a mano->controllo posizione media di riordinati e non, e quota di riordini per prodotto
def test_position_by_reorder():
    df = pd.DataFrame({"order_id": [1, 1, 1, 2, 2], "product_id": [7, 8, 9, 7, 9],
                       "add_to_cart_order": [1, 2, 3, 1, 2], "reordered": [1, 0, 0, 1, 0]})
    t = position_by_reorder(df).set_index("riordinato")
    assert t.loc[True, "pos_media"] == 0.0           # i riordinati sono sempre primi
    assert t.loc[False, "pos_media"] == pytest.approx((0.5 + 1 + 1) / 3)
    pos = item_positions(df)
    assert pos.loc[7, "quota_riordini"] == 1.0 and pos.loc[9, "pos_media"] == 1.0