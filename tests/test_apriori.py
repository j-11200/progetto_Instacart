# test del nostro apriori
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from mlxtend.frequent_patterns import apriori as mlx_apriori
from mlxtend.preprocessing import TransactionEncoder

from src.apriori import ItemsetModel, apriori, as_itemsets

# database di esempio(preso della lezione 3)
SLIDES_DB = [list("mcb"), list("mpj"), list("mb"), list("cj"),
             list("mpb"), list("mcbj"), list("cbj"), list("bc")]

# carrelli casuali con popolarità item sbilanciata(pochi item molto frequenti e tanti rari, come nei dati veri)
def random_db(n_baskets=300, n_items=25, seed=0):
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, n_items + 1)
    p /= p.sum()
    return [list(set(rng.choice(n_items, rng.integers(1, 9), p=p).tolist())) for _ in range(n_baskets)]

# approccio brute force->conto tutti i sottoinsiemi di tutti i carrelli
def brute_force(db, min_support):
    counts = {}
    for basket in db:
        items = sorted(set(basket))
        for k in range(1, len(items) + 1):
            for s in combinations(items, k):
                counts[s] = counts.get(s, 0) + 1
    n = len(db)
    return {frozenset(s): c / n for s, c in counts.items() if c / n >= min_support}

# test su db di esempio
def test_slides_example():
    patterns, _ = apriori(SLIDES_DB, min_support=3 / 8)
    got = {"".join(sorted(p)): c for p, c in zip(patterns["pattern"], patterns["count"])}
    assert got == {"b": 6, "c": 5, "m": 5, "j": 4, "bc": 4, "bm": 4, "cj": 3}

# con supporto 2 compaiono le triple {b,c,j} e {b,c,m} come nelle slide
def test_slides_example_support_2():
    patterns, _ = apriori(SLIDES_DB, min_support=2 / 8)
    triples = {"".join(p) for p in patterns.loc[patterns["length"] == 3, "pattern"]}
    assert triples == {"bcj", "bcm"}

# il nostro Apriori deve trovare esattamente gli stessi itemset e supporti della forza bruta
# parametrize lo ripete a 3 soglie
@pytest.mark.parametrize("min_support", [0.02, 0.05, 0.1])
def test_matches_brute_force(min_support):
    db = random_db()
    patterns, _ = apriori(db, min_support)
    got = as_itemsets(patterns)
    expected = brute_force(db, min_support)
    assert got.keys() == expected.keys()
    # pytest.approx confronta numeri decimali con una piccola tolleranza
    assert all(got[s] == pytest.approx(expected[s]) for s in expected)

# stesso controllo con l'Apriori di mlxtend come riferimento
@pytest.mark.parametrize("min_support", [0.01, 0.03, 0.08])
def test_matches_mlxtend(min_support):
    db = random_db(n_baskets=1000, n_items=40, seed=1)
    te = TransactionEncoder()
    df = pd.DataFrame(te.fit(db).transform(db), columns=te.columns_)
    ref = mlx_apriori(df, min_support=min_support, use_colnames=True)
    expected = dict(zip(ref["itemsets"], ref["support"]))
    got = as_itemsets(apriori(db, min_support)[0])
    assert got.keys() == expected.keys()
    assert all(got[s] == pytest.approx(expected[s]) for s in expected)

# pruning->scarto i candidati con un sotto-pattern non frequente
# a ogni livello candidati<=joined, frequenti<=candidati, e il risultato è quello della soluzione brute force
def test_pruning_never_loses_patterns():
    db = random_db(seed=3)
    model = ItemsetModel()
    patterns, stats = apriori(db, 0.03, model=model)
    assert (stats["candidates"] <= stats["joined"]).all()
    assert (stats["frequent"] <= stats["candidates"]).all()
    assert as_itemsets(patterns).keys() == brute_force(db, 0.03).keys()

# con max_len=2 l'algoritmo si ferma alle coppie anche se a supporto 2/8 ci sarebbero le triple {b,c,j} e {b,c,m}
def test_max_len():
    patterns, _ = apriori(SLIDES_DB, min_support=2 / 8, max_len=2)
    assert patterns["length"].max() == 2
