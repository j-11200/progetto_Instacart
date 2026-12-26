# caricamento e preprocessing dataset instacart

from __future__ import annotations

from pathlib import Path

import pandas as pd

ORDER_PRODUCT_COLS = ["order_id", "product_id", "add_to_cart_order", "reordered"]

# campionamento per utente su orders->scelgo a caso un determinato numero di utenti(sample_users) e tengo i loro ordini
def load_baskets(
    data_dir: str | Path,
    sample_users: int | None = None,
    seed: int = 42,
    min_basket_size: int = 2,
    cache: bool = True,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:

    # restituisce una riga per (ordine, prodotto) con user_id, add_to_cart_order e reordered
    # salvo i risultati in una cache per non rileggere l'intero dataset
    # se esiste già la leggo e salto tutto il resto
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else data_dir
    cache_file = cache_dir / f"baskets_u{sample_users or 'all'}_s{seed}_m{min_basket_size}.pkl"
    if cache and cache_file.exists():
        return pd.read_pickle(cache_file)

    # leggo solo le 3 colonne utili da tutti gli ordini e tengo solo prior e train
    orders = pd.read_csv(
        data_dir/"orders.csv",
        usecols=["order_id", "user_id", "eval_set"],
    )
    orders = orders[orders["eval_set"].isin(["prior", "train"])]

    # drop_duplicates->un utente compare una volta per ordine e lo estraggo una volta sola
    # random_state rende il campione ripetibile
    if sample_users is not None:
        users = orders["user_id"].drop_duplicates().sample(n=sample_users, random_state=seed)
        orders = orders[orders["user_id"].isin(users)]

    # lettura prodotti ordini
    # unisco prior e train e tengo solo le righe degli ordini campionati
    dtypes = {"order_id": "int32", "product_id": "int32", "add_to_cart_order": "int16", "reordered": "int8"}
    parts = [
        pd.read_csv(data_dir/f, usecols=ORDER_PRODUCT_COLS, dtype=dtypes)
        for f in ("order_products__prior.csv", "order_products__train.csv")
    ]
    op = pd.concat(parts, ignore_index=True)
    op = op[op["order_id"].isin(orders["order_id"])]

    # aggiungo user_id a ogni riga e rimuovo i duplicati (ordine,prodotto)
    df = op.merge(orders[["order_id", "user_id"]], on="order_id", how="inner")
    df = df.drop_duplicates(subset=["order_id", "product_id"])

    # rimuovo i carrelli con meno di min_basket_size prodotti(di default 2 quindi quelli con un solo item)
    # transform("size") ripete la dimensione del carrello su ogni sua riga
    # ordino per (ordine, posizione) così to_transactions conserva l'ordine di aggiunta
    sizes = df.groupby("order_id")["product_id"].transform("size")
    df = df[sizes >= min_basket_size]
    df = df.sort_values(["order_id", "add_to_cart_order"]).reset_index(drop=True)

    # controllo le posizioni prima di salvare, se i dati sono sbagliati non finiscono in cache
    check_cart_positions(df)
    if cache:
        df.to_pickle(cache_file)
    return df

# estraggo n_users utenti e tutti i loro ordini dal dataframe, se posto a None restituisco lo stesso
def subsample_users(df: pd.DataFrame, n_users: int | None, seed: int = 42) -> pd.DataFrame:
    if n_users is None:
        return df
    users = pd.Series(df["user_id"].unique()).sample(n=n_users, random_state=seed)
    return df[df["user_id"].isin(users)]

# check sugli ordini, in ogni ordine add_to_cart_order deve essere esattamente 1,2,...,n
def check_cart_positions(df: pd.DataFrame) -> None:
    g = df.groupby("order_id")["add_to_cart_order"]
    ok = (g.min() == 1) & (g.max() == g.size()) & (g.nunique() == g.size())
    bad = int((~ok).sum())
    assert bad == 0, f"{bad} ordini hanno posizioni add_to_cart_order non contigue o duplicate"

# raccoglie i prodotti di ogni ordine in una lista, essendo già ordinati per (order_id,add_to_cart_order) l'ordine di inserimento è preservato
# riutilizzo per variante con ordine
def to_transactions(df: pd.DataFrame) -> pd.Series:
    return df.groupby("order_id", sort=True)["product_id"].agg(list)

# associo al product_id il product_name per rendere leggibili i risultati
def product_names(data_dir: str | Path) -> pd.Series:
    p = pd.read_csv(Path(data_dir)/"products.csv", usecols=["product_id", "product_name"])
    return p.set_index("product_id")["product_name"]

# associo al product_id anche corsia e reparto
# usato nei notebook 03 e 05
def product_info(data_dir: str | Path) -> pd.DataFrame:
    d = Path(data_dir)
    info = pd.read_csv(d/"products.csv", usecols=["product_id", "product_name", "aisle_id", "department_id"])
    if (d/"aisles.csv").exists():
        info = info.merge(pd.read_csv(d/"aisles.csv"), on="aisle_id", how="left")
    if (d/"departments.csv").exists():
        info = info.merge(pd.read_csv(d/"departments.csv"), on="department_id", how="left")
    return info.set_index("product_id")

# statistiche campione
def describe(df: pd.DataFrame) -> pd.Series:
    sizes = df.groupby("order_id").size()
    return pd.Series(
        {
            "utenti": df["user_id"].nunique(),
            "ordini": len(sizes),
            "prodotti_distinti": df["product_id"].nunique(),
            "righe": len(df),
            "dim_media_carrello": round(sizes.mean(), 2),
            "dim_mediana_carrello": sizes.median(),
            "quota_riordinati": round(df["reordered"].mean(), 3),
        }
    )