"""
After-market trading journal updater.
Pulls today's executed trades + portfolio balance from Schwab (Retirement + Trade_and_leaps),
appends new rows to trading_journal.csv and portfolio_balance.csv.

Run:
    cd repos/portfolio_dashboard
    python jobs/journal.py
    python jobs/journal.py --date 2026-08-04
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx
import pandas as pd

JOURNAL_PATH = ROOT / "data" / "trades" / "trading_journal.csv"
BALANCE_PATH = ROOT / "data" / "trades" / "portfolio_balance.csv"

JOURNAL_COLUMNS = [
    "activity_id", "trade_date", "account", "symbol", "asset_type",
    "action", "quantity", "price", "fees", "amount", "position_effect",
    "thesis", "macro_driver", "setup", "invalidation",
    "conviction", "realized_pnl", "grade", "notes",
]

MANUAL_COLUMNS = [
    "thesis", "macro_driver", "setup", "invalidation",
    "conviction", "realized_pnl", "grade", "notes",
]

BALANCE_COLUMNS = ["date", "account", "total_value", "cash_value", "equity_value"]

_TRADER_BASE = "https://api.schwabapi.com/trader/v1"


# ---------- account helpers ----------

def _load_dotenv() -> None:
    """Minimal .env loader: sets keys from portfolio_dashboard/.env that aren't already set."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _get_suffix(env_key: str) -> str:
    """Account-number ending from .env — kept out of the code because this repo is public."""
    _load_dotenv()
    value = os.getenv(env_key, "").strip()
    if not value:
        raise RuntimeError(f"[journal] {env_key} is not set — add it to .env (see .env.example)")
    return value.lstrip("0") or value


def get_target_account_hashes() -> dict[str, str]:
    """
    Fetch all Schwab accounts and match by account number suffix.
    Returns {"Retirement": hash, "Trade_and_leaps": hash}.
    """
    from src.schwab.client import fetch_accounts

    retirement_suffix = _get_suffix("SCHWAB_ACCOUNT_RETIREMENT_SUFFIX")
    trade_suffix      = _get_suffix("SCHWAB_ACCOUNT_TRADE_SUFFIX")

    accounts = fetch_accounts()
    result: dict[str, str] = {}

    for entry in accounts:
        number = str(entry.get("accountNumber", ""))
        hash_val = str(entry.get("hashValue", "")) or number
        if number.endswith(retirement_suffix):
            result["Retirement"] = hash_val
            print(f"[journal] matched Retirement: ...{number[-4:]}")
        elif number.endswith(trade_suffix):
            result["Trade_and_leaps"] = hash_val
            print(f"[journal] matched Trade_and_leaps: ...{number[-4:]}")

    missing = [k for k in ("Retirement", "Trade_and_leaps") if k not in result]
    if missing:
        print(f"[journal] warning: could not match accounts: {missing}")
    return result


# ---------- transaction parsing ----------

def _extract_trade_items(transfer_items: list[dict]) -> tuple[dict | None, float]:
    """
    Split transferItems into the security leg and total fees.
    Security leg: positionEffect is set, or assetType not in CURRENCY/CASH_EQUIVALENT.
    Fee leg: any item with a non-null feeType (COMMISSION, TAF_FEE, SEC_FEE, etc.).
    Cash leg (CURRENCY + no feeType): skipped.
    """
    trade_item = None
    total_fees = 0.0
    for item in transfer_items:
        fee_type = item.get("feeType")
        instrument = item.get("instrument") or {}
        asset_type = str(instrument.get("assetType", "")).upper()
        position_effect = item.get("positionEffect")

        if fee_type is not None:
            total_fees += abs(float(item.get("cost", 0) or item.get("amount", 0) or 0))
        elif position_effect is not None or asset_type not in ("CURRENCY", "CASH_EQUIVALENT"):
            if trade_item is None:
                trade_item = item
    return trade_item, total_fees


def parse_transaction(tx: dict, account_name: str) -> dict | None:
    """Convert a raw Schwab transaction dict into a journal row. Returns None if not a trade fill."""
    tx_type = str(tx.get("type", "")).upper()
    if tx_type not in ("TRADE", "RECEIVE_AND_DELIVER"):
        return None

    transfer_items = tx.get("transferItems") or []
    if not transfer_items:
        return None

    trade_item, total_fees = _extract_trade_items(transfer_items)
    if trade_item is None:
        trade_item = transfer_items[0]

    instrument = trade_item.get("instrument") or {}
    symbol     = str(instrument.get("symbol", "")).strip()
    asset_type = str(instrument.get("assetType", "EQUITY")).upper()

    if not symbol:
        return None

    # Schwab v1 has no instruction field — derive action from positionEffect
    position_effect = str(trade_item.get("positionEffect", "") or "").upper()
    if position_effect == "OPENING":
        action = "BUY"
    elif position_effect == "CLOSING":
        action = "SELL"
    elif position_effect == "AUTOMATIC":
        action = "EXERCISE"
    else:
        net = float(tx.get("netAmount", 0) or 0)
        action = "BUY" if net < 0 else "SELL" if net > 0 else "UNKNOWN"

    trade_date = str(tx.get("tradeDate", tx.get("time", ""))[:10])

    return {
        "activity_id":     str(tx.get("activityId", tx.get("transactionId", ""))),
        "trade_date":      trade_date,
        "account":         account_name,
        "symbol":          symbol,
        "asset_type":      asset_type,
        "action":          action,
        "quantity":        abs(float(trade_item.get("amount", 0) or 0)),
        "price":           float(trade_item.get("price", 0) or 0),
        "fees":            round(total_fees, 4),
        "amount":          float(tx.get("netAmount", 0) or 0),
        "position_effect": position_effect,
        **{col: "" for col in MANUAL_COLUMNS},
    }


# ---------- journal IO ----------

def load_journal(path: Path = JOURNAL_PATH) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype=str)
        for col in JOURNAL_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[JOURNAL_COLUMNS]
    return pd.DataFrame(columns=JOURNAL_COLUMNS)


def append_new_trades(journal_df: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    if not new_rows:
        return journal_df
    existing_ids = set(journal_df["activity_id"].astype(str).tolist())
    fresh = [r for r in new_rows if str(r.get("activity_id", "")) not in existing_ids]
    if not fresh:
        return journal_df
    new_df = pd.DataFrame(fresh, columns=JOURNAL_COLUMNS)
    combined = pd.concat([journal_df, new_df], ignore_index=True)
    return combined.sort_values("trade_date", ascending=False).reset_index(drop=True)


def save_journal(df: pd.DataFrame, path: Path = JOURNAL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[journal] saved {len(df)} total rows -> {path}")


# ---------- portfolio balance ----------

def fetch_and_save_balance(account_hashes: dict[str, str]) -> None:
    """Pull today's account balances from Schwab and append to portfolio_balance.csv."""
    from src.schwab.client import get_access_token

    try:
        token = get_access_token()
    except Exception as exc:
        print(f"[journal] balance fetch skipped — token error: {exc}")
        return

    today = date.today().isoformat()
    rows = []

    for account_name, account_hash in account_hashes.items():
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.get(
                    f"{_TRADER_BASE}/accounts/{account_hash}",
                    headers={"Authorization": f"Bearer {token}"},
                    params={"fields": "positions"},
                )
                resp.raise_for_status()
            data = resp.json()
            acct     = data.get("securitiesAccount", data)
            balances = acct.get("currentBalances", acct.get("initialBalances", {}))

            total  = float(balances.get("liquidationValue", balances.get("accountValue", 0)) or 0)
            cash   = float(balances.get("cashBalance", balances.get("availableFunds", 0)) or 0)
            equity = float(balances.get("equity", 0) or 0)

            rows.append({
                "date":         today,
                "account":      account_name,
                "total_value":  round(total, 2),
                "cash_value":   round(cash, 2),
                "equity_value": round(equity, 2),
            })
            print(f"[journal] {account_name} balance: ${total:,.2f}")
        except Exception as exc:
            print(f"[journal] {account_name}: balance fetch failed — {exc}")

    if not rows:
        return

    if BALANCE_PATH.exists():
        balance_df = pd.read_csv(BALANCE_PATH, dtype=str)
    else:
        balance_df = pd.DataFrame(columns=BALANCE_COLUMNS)

    existing_keys = set(zip(
        balance_df.get("date", pd.Series([], dtype=str)).tolist(),
        balance_df.get("account", pd.Series([], dtype=str)).tolist(),
    ))
    fresh = [r for r in rows if (r["date"], r["account"]) not in existing_keys]

    if fresh:
        new_df = pd.DataFrame(fresh, columns=BALANCE_COLUMNS)
        combined = pd.concat([balance_df, new_df], ignore_index=True)
        BALANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(BALANCE_PATH, index=False)
        print(f"[journal] saved portfolio balance -> {BALANCE_PATH}")
    else:
        print(f"[journal] balance already recorded for {today} — skipping")


# ---------- main ----------

def main(target_date: date | None = None) -> None:
    from src.common.env import load_env
    from src.schwab.client import fetch_transactions

    load_env()
    target_date = target_date or date.today()
    date_str = target_date.isoformat()
    print(f"[journal] pulling trades for {date_str}")

    try:
        account_hashes = get_target_account_hashes()
    except Exception as exc:
        print(f"[journal] could not fetch account hashes: {exc}")
        return
    if not account_hashes:
        print("[journal] no accounts matched — check SCHWAB_ACCOUNT_*_SUFFIX in .env")
        return

    # --- transactions ---
    all_rows: list[dict] = []
    for account_name, account_hash in account_hashes.items():
        try:
            txns = fetch_transactions(account_hash, date_str, date_str)
            print(f"[journal] {account_name}: {len(txns)} transactions")
            for tx in txns:
                row = parse_transaction(tx, account_name)
                if row:
                    all_rows.append(row)
        except Exception as exc:
            print(f"[journal] {account_name}: fetch failed — {exc}")

    journal_df = load_journal()
    updated = append_new_trades(journal_df, all_rows)
    new_count = len(updated) - len(journal_df)
    save_journal(updated)
    print(f"[journal] done — {new_count} new rows added ({len(all_rows)} fetched, {len(all_rows) - new_count} duplicates skipped)")

    # --- portfolio balance ---
    fetch_and_save_balance(account_hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pull today's Schwab trades + balance into CSVs")
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD (default: today)")
    args = parser.parse_args()
    target = date.fromisoformat(args.date) if args.date else None
    main(target_date=target)
