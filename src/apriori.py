# apriori level-wise

# il motore "apriori" è separato dal "modello di pattern" ed è uguale per tutti i modelli
# cosa fa il modello: 
# 1)come unire due pattern frequenti in un candidato(join) 
# 2)quali sottopattern devono essere frerquenti(pruning) 
# 3)quali pattern contiene un carrello(conteggio)

# modelli disponibili:
# ItemsetModel->itemset classici(senza ordine)
# AnchoredWindowModel(w)->ancora + insieme di prodotti aggiunti entro w posizioni dopo l'ancora(ordine relativo)
# ChainedWindowModel(w)->sequenza con ogni passo entro w posizioni (anti-monotonicità parziale)

from __future__ import annotations

import time
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable

import pandas as pd

Pattern = tuple  # un pattern è una tupla di item; per gli itemset è ordinata (canonica)

# modello market-basket classico 
class ItemsetModel:
    name = "itemset"

    # coppie candidate prodotte dalla join con k=2->tutte le coppie non ordinate
    def n_pairs(self, n_items: int) -> int:
        return n_items * (n_items - 1) // 2

    # forma canonica di un pattern->{b,c} e {c,b} si contano come lo stesso pattern
    # per un insieme,item in ordine crescente.
    def canonical(self, pattern: Pattern) -> Pattern:
        return tuple(sorted(pattern))

    # generazione candidati, unisce due itemset di (k-1) elementi con i primi k-2 item uguali
    # gli itemset sono tuple ordinate, per esempio {b,c} e {b,m} hanno prefisso (b,) e danno (b,c,m)
    # raggruppando per prefisso si evita di confrontare tutte le coppie
    def join(self, frequent_prev: set[Pattern]) -> Iterable[Pattern]:
        by_prefix: dict[Pattern, list] = defaultdict(list)
        for p in frequent_prev:
            by_prefix[p[:-1]].append(p[-1])
        for prefix, lasts in by_prefix.items():
            lasts.sort()
            for a, b in combinations(lasts, 2):
                yield prefix + (a, b)

    # sotto-pattern di lunghezza k-1 che l'anti-monotonicità obbliga a essere frequenti
    # sottoinsiemi di k-1 elementi tali che supp(X) >= supp(Y) se X ⊆ Y
    def subpatterns(self, candidate: Pattern) -> Iterable[Pattern]:
        return (candidate[:i] + candidate[i + 1:] for i in range(len(candidate)))

    # tutti i k-itemset del carrello sono composti da item 'useful' già in forma canonica(tupla ordinata)
    # transaction trimming->un item che non compare in nessun candidato può essere filtrato subito(le posizioni non contano)
    def patterns_in(self, basket: list, k: int, useful: set) -> Iterable[Pattern]:
        return combinations(sorted(i for i in basket if i in useful), k)

# finestra ancorata-> un'ancora A ed un insieme di item aggiunti entro 'window' posizioni dopo A in qualsiasi ordine(ordine relativo)
# pattern canonico->(A,b1,b2,...) con b1<b2<...
# anti-monotonicità->togliendo un item dall'insieme gli altri restano sicuramente entro 'window' posizioni dall'ancora
# subpatterns tiene sempre l'ancora(il nostro punto di partenza), rimuoverla potrebbe invalidare il sotto-pattern(il nuovo primo elemento potrebbe non precedere gli altri)
# NOTA->se window=None non c'è limite alla finestra, conta solo che b1 e b2 siano aggiunti dopo A
class AnchoredWindowModel:
    # check su window
    def __init__(self, window: int | None = None):
        if window is not None and window < 1:
            raise ValueError("window deve essere >= 1 oppure None (nessun limite)")
        self.window = window
        self.name = f"anchored_w{window if window is not None else 'inf'}"

    # coppie ordinate: (A, B)!=(B, A)
    def n_pairs(self, n_items: int) -> int:
        return n_items * (n_items - 1)

    # primo elemento(ancora) fissato, il resto è un insieme da ordinare
    def canonical(self, pattern: Pattern) -> Pattern:
        return (pattern[0],) + tuple(sorted(pattern[1:]))

    def join(self, frequent_prev: set[Pattern]) -> Iterable[Pattern]:
        level = len(next(iter(frequent_prev)))
        if level == 1:
            # tutte le coppie ordinate di item frequenti
            items = sorted(p[0] for p in frequent_prev)
            for a in items:
                for b in items:
                    if a != b:
                        yield (a, b)
            return
        # da 3 in su stessa ancora e stessi primi elementi dell'insieme, come per gli itemset
        by_prefix: dict[Pattern, list] = defaultdict(list)
        for p in frequent_prev:
            by_prefix[p[:-1]].append(p[-1])
        for prefix, lasts in by_prefix.items():
            lasts.sort()
            for a, b in combinations(lasts, 2):
                yield prefix + (a, b)

    # rimuovo un elemento dall'insieme ma mai l'ancora
    def subpatterns(self, candidate: Pattern) -> Iterable[Pattern]:
        return (candidate[:i] + candidate[i + 1:] for i in range(1, len(candidate)))

    # per ogni ancora calcolo le combinazioni di k-1 prodotti 'useful' entro la finestra
    # non posso filtrare prima perchè cambierebbero le distanze
    def patterns_in(self, basket: list, k: int, useful: set) -> Iterable[Pattern]:
        width = self.window if self.window is not None else len(basket)
        for i, a in enumerate(basket):
            if a not in useful:
                continue
            after = [b for b in basket[i + 1:i + 1 + width] if b in useful]
            if len(after) >= k - 1:
                for rest in combinations(sorted(after), k - 1):
                    yield (a,) + rest

# finestra a catena->sequenza <x1,x2,...,xk>, ogni passo(distanza tra 2 elementi consecutivi) sarà lungo al massimo 'window'
# occorrenza-> 1<=pos(x_{i+1}) - pos(x_i)<= window per ogni i. Qui l'ordine conta tutto:<pasta, salsa, formaggio>!=<pasta, formaggio, salsa>
# anti-monotonicità PARZIALE-> togliendo il primo o l'ultimo elemento i passi restanti non cambiano quindi prefisso e suffisso compaiono dove compare la sequenza
# togliendo un elemento in mezzo alla sequenza i suoi due vicini possono distare fino a 2*window: quel sotto-pattern può essere meno frequente della sequenza intera.
# controesempio con window=1 e carrello [pasta, salsa, formaggio]:<pasta, salsa, formaggio> compare, <pasta, formaggio> no (distanza 2)
# NOTA->prune="safe": il pruning controlla solo prefisso e suffisso (corretto, come GSP)
# NOTA->prune="all":  il pruning controlla tutti i sotto-pattern, serve solo a mostrare sui dati quali pattern frequenti verrebbero persi
class ChainedWindowModel:
    # check window e prune
    def __init__(self, window: int | None = None, prune: str = "safe"):
        if window is not None and window < 1:
            raise ValueError("window deve essere >= 1 oppure None (nessun limite)")
        if prune not in ("safe", "all"):
            raise ValueError("prune deve essere 'safe' oppure 'all'")
        self.window, self.prune = window, prune
        self.name = f"chained_w{window if window is not None else 'inf'}_{prune}"

    def n_pairs(self, n_items: int) -> int:
        return n_items * (n_items - 1)

    # una sequenza è già nella sua forma unica
    def canonical(self, pattern: Pattern) -> Pattern:
        return tuple(pattern)                  

    def join(self, frequent_prev: set[Pattern]) -> Iterable[Pattern]:
        level = len(next(iter(frequent_prev)))
        if level == 1:
            items = sorted(p[0] for p in frequent_prev)
            for a in items:
                for b in items:
                    if a != b:
                        yield (a, b)
            return
        # join di GSP: s e t si uniscono se s senza il primo elemento = t senza l'ultimo
        # <pasta, salsa> + <salsa, formaggio> -> <pasta, salsa, formaggio>
        by_prefix: dict[Pattern, list] = defaultdict(list)
        for t in frequent_prev:
            by_prefix[t[:-1]].append(t[-1])
        for seq in frequent_prev:
            for last in by_prefix.get(seq[1:], ()):
                if last not in seq:
                    yield seq + (last,)

    def subpatterns(self, candidate: Pattern) -> Iterable[Pattern]:
        if self.prune == "safe":
            return (candidate[1:], candidate[:-1])
        return (candidate[:i] + candidate[i + 1:] for i in range(len(candidate)))

    # tutte le catene di k prodotti 'useful' con passi<=window(calcolate sulle posizioni originali del carrello)
    def patterns_in(self, basket: list, k: int, useful: set) -> Iterable[Pattern]:
        width = self.window if self.window is not None else len(basket)
        positions = [i for i, x in enumerate(basket) if x in useful]
        chains = [(i,) for i in positions]
        for _ in range(k - 1):
            chains = [c + (j,) for c in chains for j in positions if c[-1] < j <= c[-1] + width]
        return (tuple(basket[i] for i in c) for c in chains)

# trovo tutti i pattern con supporto relativo >= min_support
# restituisce: 1)patterns->una riga per pattern frequente(pattern, length, count, support) e 
#              2)stats->una riga per livello k(candidati dal join, candidati dopo il pruning,frequenti, secondi)
def apriori(
    transactions: Iterable[list],
    min_support: float,
    model=None,
    max_len: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
   
    model = model or ItemsetModel()
    transactions = list(transactions)
    n = len(transactions)

    def is_frequent(count: int) -> bool:
        # Stesso confronto di mlxtend (count / n >= min_support), per avere risultati identici.
        return count / n >= min_support

    records, stats = [], []

    # livello 1:una scansione per contare i singoli item
    t0 = time.perf_counter()
    item_counts = Counter(item for basket in transactions for item in basket)
    frequent = {(item,): c for item, c in item_counts.items() if is_frequent(c)}
    stats.append({"k": 1, "joined": len(item_counts), "candidates": len(item_counts),
                  "frequent": len(frequent), "seconds": time.perf_counter() - t0})

    k = 1
    while frequent:
        records.extend((p, k, c) for p, c in frequent.items())
        k += 1
        if max_len is not None and k > max_len:
            break

        t0 = time.perf_counter()
        prev = set(frequent)

        if k == 2:
            # livello 2:coppie contate direttamente
            # ogni coppia di item frequenti è un candidato(i suoi sotto-pattern sono singoli item,tutti frequenti), quindi il pruning non toglie nulla
            # invece di costruire l'insieme di tutte le coppie candidate si contano solo quelle che compaiono davvero nei carrelli(metodo delle triple)
            joined = model.n_pairs(len(prev))
            useful = {p[0] for p in prev}
            counts: Counter = Counter()
            for basket in transactions:
                if len(basket) >= 2:
                    counts.update(model.patterns_in(basket, 2, useful))
            frequent = {p: c for p, c in counts.items() if is_frequent(c)}
            stats.append({"k": 2, "joined": joined, "candidates": joined,
                          "frequent": len(frequent), "seconds": time.perf_counter() - t0})
            continue

        # generazione dei candidati:join + pruning(principio Apriori)
        joined = 0
        candidates = set()
        for c in model.join(prev):
            joined += 1
            if all(s in prev for s in model.subpatterns(c)):
                candidates.add(c)
        if not candidates:
            stats.append({"k": k, "joined": joined, "candidates": 0, "frequent": 0,
                          "seconds": time.perf_counter() - t0})
            break

        # conteggio->singola scansione del db
        # 'useful' item->item presenti in almeno un candidato
        # gli item che non compaiono in nessun candidato non possono far parte di nessun pattern da contare, il modello li salta
        # nei modelli con finestra rimuovo gli item dopo aver fissato le posizioni per non alterare le distanze
        useful = {item for c in candidates for item in c}
        counts = Counter()
        for basket in transactions:
            if len(basket) >= k:
                counts.update(p for p in model.patterns_in(basket, k, useful) if p in candidates)

        frequent = {p: c for p, c in counts.items() if is_frequent(c)}
        stats.append({"k": k, "joined": joined, "candidates": len(candidates),
                      "frequent": len(frequent), "seconds": time.perf_counter() - t0})

    patterns = pd.DataFrame(records, columns=["pattern", "length", "count"])
    patterns["support"] = patterns["count"] / n
    patterns = patterns.sort_values(["length", "support"], ascending=[True, False]).reset_index(drop=True)
    return patterns, pd.DataFrame(stats)

# {frozenset: supporto}, per confrontare i risultati con mlxtend (che usa frozenset)
def as_itemsets(patterns: pd.DataFrame) -> dict[frozenset, float]:
    return {frozenset(p): s for p, s in zip(patterns["pattern"], patterns["support"])}

# conta in quanti carrelli compare ciascun pattern indicato anche se non è frequente
def count_patterns(transactions: Iterable[list], model, patterns: Iterable[Pattern]) -> dict:
    patterns = [model.canonical(p) for p in patterns]
    by_len: dict[int, set] = defaultdict(set)
    for p in patterns:
        by_len[len(p)].add(p)
    transactions = list(transactions)
    counts: Counter = Counter()
    for k, pats in by_len.items():
        useful = {i for p in pats for i in p}
        for basket in transactions:
            if len(basket) >= k:
                counts.update(p for p in model.patterns_in(basket, k, useful) if p in pats)
    return {p: counts.get(p, 0) for p in patterns}

# verifica antimonotonicità
# per ogni pattern frequente di lunghezza >= 3 e per ogni posizione i, toglie l'elemento i e confronta i conteggi. 
# 'garantito' indica se il modello usa quel sotto-pattern nel pruning(se la teoria garantisce count(sotto-pattern)>=count(pattern))
# 'violazione' dice se sui dati il sotto-pattern è meno frequente del pattern
# una violazione su un sotto-pattern garantito sarebbe un errore; su uno non garantito è proprio il motivo per cui non lo si usa
def check_antimonotonicity(transactions: Iterable[list], model, patterns: pd.DataFrame) -> pd.DataFrame:
    long = patterns[patterns["length"] >= 3]
    rows = []
    for p, c in zip(long["pattern"], long["count"]):
        guaranteed = {model.canonical(s) for s in model.subpatterns(p)}
        for i in range(len(p)):
            sub = model.canonical(p[:i] + p[i + 1:])
            rows.append({"pattern": p, "tolto": i, "sotto_pattern": sub, "count": c,
                         "garantito": sub in guaranteed})
    out = pd.DataFrame(rows, columns=["pattern", "tolto", "sotto_pattern", "count", "garantito"])
    sub_counts = count_patterns(transactions, model, out["sotto_pattern"])
    out["count_sotto"] = out["sotto_pattern"].map(sub_counts)
    out["violazione"] = out["count_sotto"] < out["count"]
    return out
