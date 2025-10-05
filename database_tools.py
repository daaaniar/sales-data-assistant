from __future__ import annotations
import os
import sqlite3
import random
from datetime import datetime, timedelta
from typing import List

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "sales.db")

SCHEMA_SQL = {
    "customers": """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            segment TEXT NOT NULL,
            city TEXT NOT NULL,
            country TEXT NOT NULL
        );
    """,
    "products": """
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL
        );
    """,
    "orders": """
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
        );
    """,
    "order_items": """
        CREATE TABLE IF NOT EXISTS order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            discount REAL NOT NULL DEFAULT 0.0,
            FOREIGN KEY(order_id) REFERENCES orders(order_id),
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );
    """,
}

CITIES = [
    ("Jakarta", "Indonesia"),
    ("Bandung", "Indonesia"),
    ("Surabaya", "Indonesia"),
    ("Medan", "Indonesia"),
    ("Yogyakarta", "Indonesia"),
    ("Bogor", "Indonesia"),
]
SEGMENTS = ["Consumer", "Corporate", "SMB"]
CATEGORIES = ["Laptop", "Monitor", "Accessory", "Printer", "Networking"]

PRODUCTS = [
    ("ZenBook 14", "Laptop", 14990000),
    ("ThinkPad X1", "Laptop", 24500000),
    ("MacBook Air M2", "Laptop", 19500000),
    ("BenQ PD2700U", "Monitor", 7500000),
    ("LG UltraWide 34", "Monitor", 8999000),
    ("Logitech MX Master 3S", "Accessory", 1499000),
    ("Keychron K6", "Accessory", 1299000),
    ("HP LaserJet Pro", "Printer", 3450000),
    ("Canon Pixma G3020", "Printer", 2899000),
    ("TP-Link Archer AX50", "Networking", 1599000),
]


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_database(seed: int = 42, months: int = 12) -> str:
    """Create tables and populate with synthetic sales data.

    NOTE: Orders are generated ONLY within 2020-01-01 .. 2025-12-31.

    - Creates ~50 customers
    - Inserts products from PRODUCTS
    - Generates ~1200 orders with 1–4 items each in the fixed date range
    """
    random.seed(seed)
    if os.path.exists(DB_PATH) and os.path.getsize(DB_PATH) > 0:
        return f"Database already initialized at {DB_PATH}"

    with _connect() as conn:
        cur = conn.cursor()
        for ddl in SCHEMA_SQL.values():
            cur.execute(ddl)

        # Customers
        cust_rows = []
        for i in range(1, 51):
            city, country = random.choice(CITIES)
            seg = random.choice(SEGMENTS)
            cust_rows.append((i, f"Customer {i:03d}", seg, city, country))
        cur.executemany(
            "INSERT INTO customers(customer_id, name, segment, city, country) VALUES (?, ?, ?, ?, ?)",
            cust_rows,
        )

        # Products
        prod_rows = []
        for pid, (name, cat, price) in enumerate(PRODUCTS, start=1):
            prod_rows.append((pid, name, cat, float(price)))
        cur.executemany(
            "INSERT INTO products(product_id, name, category, price) VALUES (?, ?, ?, ?)",
            prod_rows,
        )

        # ---------------------------
        # Orders & items across 2020-01-01 .. 2025-12-31  (PATCHED)
        # ---------------------------
        start_date = datetime(2020, 1, 1)
        end_date = datetime(2025, 12, 31)
        total_days = (end_date - start_date).days

        order_id = 1
        item_id = 1
        for _ in range(1200):  # ~1200 orders
            cust_id = random.randint(1, 50)
            # pick a random day in the fixed range
            delta_days = random.randint(0, total_days)
            odt = start_date + timedelta(days=delta_days)

            cur.execute(
                "INSERT INTO orders(order_id, customer_id, order_date) VALUES (?, ?, ?)",
                (order_id, cust_id, odt.strftime("%Y-%m-%d")),
            )

            # 1–4 items per order
            for _ in range(random.randint(1, 4)):
                product_id = random.randint(1, len(PRODUCTS))
                qty = random.randint(1, 5)
                discount = random.choice([0.0, 0.05, 0.1, 0.15]) if random.random() < 0.25 else 0.0
                cur.execute(
                    "INSERT INTO order_items(order_item_id, order_id, product_id, quantity, discount) VALUES (?, ?, ?, ?, ?)",
                    (item_id, order_id, product_id, qty, discount),
                )
                item_id += 1

            order_id += 1

        conn.commit()

    return f"Database initialized with sample data at {DB_PATH}"


def text_to_sql(sql_query: str) -> pd.DataFrame:
    """Execute SQL and return a pandas DataFrame.
    Raises sqlite3.Error for invalid SQL. Use this to feed charts in Streamlit.
    """
    with _connect() as conn:
        df = pd.read_sql_query(sql_query, conn)
    return df


def get_database_info() -> str:
    """Return schema and first 3 rows per table for quick discovery."""
    with _connect() as conn:
        cur = conn.cursor()
        # schema
        schema_lines: List[str] = ["# Database schema (SQLite)"]
        for tbl in ("customers", "products", "orders", "order_items"):
            schema_lines.append(f"\n## {tbl}")
            cur.execute(f"PRAGMA table_info({tbl})")
            cols = cur.fetchall()
            for cid, name, ctype, notnull, dflt, pk in cols:
                schema_lines.append(f"- {name} ({ctype}){' PRIMARY KEY' if pk else ''}")
        # samples
        schema_lines.append("\n# Sample rows (top 3)")
        for tbl in ("customers", "products", "orders", "order_items"):
            df = pd.read_sql_query(f"SELECT * FROM {tbl} LIMIT 3", conn)
            try:
                schema_lines.append(f"\n### {tbl}\n" + df.to_markdown(index=False))
            except Exception:
                # fallback jika tabulate belum terinstal
                schema_lines.append(f"\n### {tbl}\n" + df.head(3).to_string(index=False))
    return "\n".join(schema_lines)
