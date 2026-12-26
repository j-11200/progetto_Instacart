# analisi coppie ordinate
# idea->supporto e confidenza crescono sempre con k(dim finestra)
# ogni conteggio va confrontato con quello atteso(se i prodotti sono stati aggiunti in ordine casuale) ovvero il modello nullo
# notazione->per una coppia {A, B} in un carrello di n prodotti:
#  d = pos(B)-pos(A) (con segno). "B entro k dopo A" <=> 1<=d<= k e "A entro k dopo B" <=> -k<=d<=-1

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

# modello nullo
# se il carrello è in ordine casuale->P(1<= pos(B)-pos(A)<= k)
# le coppie ordinate di posizioni (i,j) con i!=j sono n(n-1) tutte equiprobabili
# quelle con distanza d=j-i sono n-d, quindi le favorevoli(distanza da 1 a k) sono sum_{d=1..m} (n-d) = (m*n)-m(m+1)/2 con m=min(k,n-1)
# per k>=n-1(senza nessun limite) la finestra copre tutto il carrello->si ottiene 1/2(A prima di B ha probabilità 1/2)
# n e k possono essere array numpy, k può essere np.inf
def p_within(n, k) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    m = np.minimum(k, n - 1)
    return (m * n - m * (m + 1) / 2) / (n * (n - 1))

# P(r prodotti indicati cadano TUTTI entro k posizioni dopo l'ancora) con ordine casuale(carrello sempre di n elementi)
# le posizioni (ancora, r prodotti) sono r+1 posizioni distinte scelte a caso->n(n-1)...(n-r) possibili disposizioni ordinate
# se l'ancora è in posizione i(partendo da 0), dopo di lei ci sono m_i = min(k, n-1-i) posti utili
# e gli r prodotti vi si dispongono in m_i(m_i-1)...(m_i-r+1) modi. Per r=1 è p_within(n, k)
def p_anchor_set(n: int, k, r: int) -> float:
    if n < r + 1:
        return 0.0
    kk = n if k is None or k == np.inf else int(k)
    favourable = sum(math.perm(min(kk, n - 1 - i), r) for i in range(n))
    return favourable / math.perm(n, r + 1)

# P(|pos(B)-pos(A)|=delta) con ordine casuale->2(n-delta)/(n(n - 1)), 0 se delta >= n
def p_abs_distance(n, delta) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    return np.where(delta < n, 2 * (n - delta) / (n * (n - 1)), 0.0)

# distanze osservate
# un evento per ogni carrello che contiene una delle coppie {A, B} indicate
# 'pairs'->coppie non ordinate (tuple con A<B), per esempio le coppie frequenti della baseline
# restituisce un DataFrame con colonne a,b con (a<b), d=pos(b)-pos(a) con segno, n=lunghezza del carrello
def pair_distances(transactions, pairs) -> pd.DataFrame:
    pairs = {tuple(sorted(p)) for p in pairs}
    useful = {i for p in pairs for i in p}
    cols = {"a": [], "b": [], "d": [], "n": []}
    for basket in transactions:
        pos = {item: i for i, item in enumerate(basket) if item in useful}
        if len(pos) < 2:
            continue
        n = len(basket)
        for x, y in combinations(sorted(pos), 2):
            if (x, y) in pairs:
                cols["a"].append(x)
                cols["b"].append(y)
                cols["d"].append(pos[y] - pos[x])
                cols["n"].append(n)
    ev = pd.DataFrame(cols)
    return ev.astype({"d": "int32", "n": "int32"}) if len(ev) else ev

# stessi carrelli ma ordine interno rimescolato ovvero il caso "ordine casuale" su cui il modello nullo deve valere
def shuffle_baskets(transactions: pd.Series, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return transactions.map(lambda b: [b[i] for i in rng.permutation(len(b))])

# quale k scegliere?
# per ogni k calcola la quota delle co-occorrenze con |d|<=k osservata,attesa e il loro rapporto
# considera entrambe le direzioni(usa |d|), aggregando tutte le coppie per rispondere a
# "i prodotti che stanno insieme vengono aggiunti VICINI più di quanto farebbe il caso?"
def proximity_curve(events: pd.DataFrame, ks) -> pd.DataFrame:
    d, n = np.abs(events["d"].to_numpy()), events["n"].to_numpy()
    rows = []
    for k in ks:
        kk = np.inf if k is None else k
        obs = float(np.mean(d <= kk))
        exp = float(np.mean(2 * p_within(n, kk)))
        rows.append({"k": "inf" if k is None else k, "osservata": obs, "attesa": exp, "lift_prossimita": obs / exp})
    return pd.DataFrame(rows)

# la k più grande tale che a TUTTE le distanze 1..k l'eccesso di co-occorrenze sia significativo
# NOTA->significativo intendiamo che z>z_min, dove z=(osservate-attese)/deviazione standard attesa
# un rapporto appena sopra 1 potrebbe essere solo rumore, allargare la finestra oltre k aggiunge coppie che non sono più vicine del caso
def suggested_window(hist: pd.DataFrame, z_min: float = 3.0) -> int:
    above = (hist.sort_values("distanza")["z"] > z_min).to_numpy()
    return int(above.argmin()) if not above.all() else int(len(above))

# co-occorrenze a distanza |d|=1..max_delta, osservate, attese con ordine casuale, rapporto, z
# ogni co-occorrenza cade a distanza delta con probabilità p=p_abs_distance(n, delta)
# le attese sono la somma delle p, la varianza la somma di p(1-p)(somma di Bernoulli indipendenti)
def distance_histogram(events: pd.DataFrame, max_delta: int = 30) -> pd.DataFrame:
    d, n = np.abs(events["d"].to_numpy()), events["n"].to_numpy()
    deltas = np.arange(1, max_delta + 1)
    observed, expected, var = [], [], []
    for x in deltas:
        p = p_abs_distance(n, x)
        observed.append(int((d == x).sum()))
        expected.append(p.sum())
        var.append((p * (1 - p)).sum())
    observed, expected, sd = np.array(observed), np.array(expected), np.sqrt(var)
    ratio = np.divide(observed, expected, out=np.full(len(deltas), np.nan), where=expected > 0)
    z = np.divide(observed - expected, sd, out=np.full(len(deltas), np.nan), where=sd > 0)
    return pd.DataFrame({"distanza": deltas, "osservate": observed, "attese": expected, "rapporto": ratio, "z": z})

# tabella per coppia ordinata
# metriche per ogni coppia ORDINATA(x->y) con finestra k (None=nessun limite)
# count          carrelli in cui y è aggiunto entro k posizioni dopo x
# expected       lo stesso conteggio atteso con ordine casuale (somma di p_within sui carrelli della coppia)
# support        count/numero di carrelli
# confidence     count/carrelli con x                      = P(y entro k dopo x | x)
# direction      count/carrelli con x e y                  = P(y entro k dopo x | x e y insieme)
# prox_lift      count/expected   (1->come il caso, >1->più vicini/più "dopo" del caso)
# z              (count-expected)/deviazione standard attesa
def window_table(events: pd.DataFrame, k, item_counts: pd.Series, n_baskets: int) -> pd.DataFrame:
    kk = np.inf if k is None else k
    ev = events.copy()
    p = p_within(ev["n"].to_numpy(), kk)
    ev["p"], ev["var"] = p, p * (1 - p)
    ev["fwd"] = (ev["d"] >= 1) & (ev["d"] <= kk)       # b entro k dopo a
    ev["bwd"] = (ev["d"] <= -1) & (ev["d"] >= -kk)     # a entro k dopo b
    g = ev.groupby(["a", "b"]).agg(together=("d", "size"), fwd=("fwd", "sum"), bwd=("bwd", "sum"),
                                   expected=("p", "sum"), var=("var", "sum")).reset_index()
    a_to_b = g.rename(columns={"a": "x", "b": "y", "fwd": "count"}).drop(columns="bwd") # ogni coppia {a,b} produce due righe, a->b e b->a
    b_to_a = g.rename(columns={"b": "x", "a": "y", "bwd": "count"}).drop(columns="fwd")
    t = pd.concat([a_to_b, b_to_a], ignore_index=True)

    t["support"] = t["count"] / n_baskets
    t["confidence"] = t["count"] / t["x"].map(item_counts)
    t["direction"] = t["count"] / t["together"]
    t["prox_lift"] = t["count"] / t["expected"]
    t["z"] = (t["count"] - t["expected"]) / np.sqrt(t["var"])
    t.insert(2, "k", "inf" if k is None else k)
    return t.drop(columns="var").sort_values("prox_lift", ascending=False).reset_index(drop=True)

# prossimità per categoria di coppia(stessa corsia/stesso reparto/reparti diversi)
def pair_category(a, b, info: pd.DataFrame) -> pd.Series:
    a, b = pd.Series(a), pd.Series(b)
    aisle_a, aisle_b = a.map(info["aisle_id"]).to_numpy(), b.map(info["aisle_id"]).to_numpy()
    dept_a, dept_b = a.map(info["department_id"]).to_numpy(), b.map(info["department_id"]).to_numpy()
    return pd.Series(np.select([aisle_a == aisle_b, dept_a == dept_b], # np.select prende la prima condizione vera, quindi la corsia va controllata prima del reparto
                               ["stessa corsia", "stesso reparto"], "reparti diversi"), index=a.index)

# curva di prossimità divisa per categoria di copppia, quante coppie e quante co-occorrenze ha ognuna
def proximity_by_category(events: pd.DataFrame, info: pd.DataFrame, ks) -> pd.DataFrame:
    cat = pair_category(events["a"], events["b"], info).to_numpy()
    parts = []
    for c in ["stessa corsia", "stesso reparto", "reparti diversi"]:
        ev = events[cat == c]
        if len(ev):
            n_pairs = len(ev[["a", "b"]].drop_duplicates())
            parts.append(proximity_curve(ev, ks).assign(categoria=c, coppie=n_pairs, co_occorrenze=len(ev)))
    return pd.concat(parts, ignore_index=True)

# tendenza posizionale dei singoli prodotti (confondente)
# posizione normalizzata di ogni riga->(add_to_cart_order-1)/(n-1), da 0(primo) a 1(ultimo)
def relative_positions(df: pd.DataFrame) -> pd.Series:
    n = df.groupby("order_id")["product_id"].transform("size")
    return (df["add_to_cart_order"] - 1) / (n - 1)

# per ogni prodotto posizione media normalizzata(come prima 0 indica primo), carrelli in cui appare e quota di riordini
# se A tende a essere aggiunto presto e B tardi, "A prima di B" esce anche senza alcun legame tra i due
# bisogna controllarlo prima di interpretare una coppia come direzionale
def item_positions(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"pos": relative_positions(df), "reordered": df["reordered"], "product_id": df["product_id"]})
    out = out.groupby("product_id").agg(pos_media=("pos", "mean"), carrelli=("pos", "size"),
                                         quota_riordini=("reordered", "mean"))
    return out

# posizione media normalizzata delle righe riordinate e non riordinate(0=inizio carrello)
def position_by_reorder(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"pos": relative_positions(df), "riordinato": df["reordered"].astype(bool)})
    return t.groupby("riordinato")["pos"].agg(pos_media="mean", righe="size").reset_index()

# pattern "ancora+insieme" di lunghezza qualsiasi
# metriche per pattern ancorati (A,b1,...,br)->"dopo A, entro k aggiunte, arrivano b1..br"
# count       carrelli in cui tutti i b cadono entro k posizioni dopo A
# together    carrelli che contengono A e tutti i b, in qualsiasi ordine (supporto dell'itemset)
# expected    count atteso con ordine casuale (somma di p_anchor_set sui carrelli 'together')
# share       count/together->quota delle co-occorrenze in cui l'ordine è "A e poi gli altri, vicini"
# prox_lift   count/expected
# z           (count-expected)/deviazione standard come per le coppie
# confidence  count/carrelli con A
def anchored_table(transactions, patterns, k, item_counts: pd.Series, n_baskets: int) -> pd.DataFrame:
    patterns = [tuple(p) for p in patterns]
    groups: dict[tuple, list] = defaultdict(list)          # itemset ordinato->pattern ancorati
    for p in patterns:
        groups[tuple(sorted(p))].append(p)
    sizes = sorted({len(g) for g in groups})
    useful = {i for p in patterns for i in p}
    kk = np.inf if k is None else k
    acc = {p: [0, 0, 0.0, 0.0] for p in patterns}          # count, together, expected, var
    cache: dict = {}
    for basket in transactions:
        pos = {x: i for i, x in enumerate(basket) if x in useful}
        if len(pos) < 2:
            continue
        n, present = len(basket), sorted(pos)
        for size in sizes:
            for combo in combinations(present, size):
                for p in groups.get(combo, ()):
                    key = (n, size - 1)
                    if key not in cache: # la probabilità dipende solo da (n, r): la calcolo una volta e la riuso
                        cache[key] = p_anchor_set(n, k, size - 1)
                    pr = cache[key]
                    a = acc[p]
                    a[1] += 1
                    a[2] += pr
                    a[3] += pr * (1 - pr)
                    start = pos[p[0]]
                    if all(start < pos[b] <= start + kk for b in p[1:]):
                        a[0] += 1
    t = pd.DataFrame([(p, p[0], p[1:], *v) for p, v in acc.items()],
                     columns=["pattern", "ancora", "insieme", "count", "together", "expected", "var"])
    t["support"] = t["count"] / n_baskets
    t["share"] = t["count"] / t["together"]
    t["prox_lift"] = t["count"] / t["expected"]
    t["z"] = (t["count"] - t["expected"]) / np.sqrt(t["var"])
    t["confidence"] = t["count"] / t["ancora"].map(item_counts)
    t.insert(1, "k", "inf" if k is None else k)
    return t.drop(columns="var").sort_values("prox_lift", ascending=False).reset_index(drop=True)

# forma leggibile per pattern ancorato
def name_pattern(pattern, names: pd.Series, sep: str = " → ") -> str:
    anchor, rest = pattern[0], pattern[1:]
    return f"{names.get(anchor, anchor)}{sep}{{{', '.join(str(names.get(i, i)) for i in rest)}}}"

# aggiungo i nomi dei prodotti oltre che gli id per leggere i risultati
def with_names(table: pd.DataFrame, names: pd.Series, cols=("x", "y")) -> pd.DataFrame:
    out = table.copy()
    for c in cols:
        out.insert(out.columns.get_loc(c) + 1, f"{c}_nome", out[c].map(names))
    return out
