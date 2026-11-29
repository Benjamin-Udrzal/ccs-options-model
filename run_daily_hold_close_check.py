"""
Entry point for the "Daily Hold/Close Check" GitHub Actions workflow.

For every OPEN position in your Google Sheet tracker, fetches today's prices, computes the
same features the model was trained on, and sends a Telegram message recommending "keep
holding" or "consider closing" for each — purely advisory, this never touches the sheet
itself. You'd act on a recommendation the same way as any other close, via the existing
"closed <strike> <ticker> <profit>" Telegram command.

EXPIRY RULE: independently of the model, any open position whose short (first-expiring) call has
EXPIRY_CLOSE_TRADING_DAYS or fewer US market days left is always advised to close, even if it
can't be scored (missing prices, IV etc.).

WHY THIS NEEDS ITS OWN STATE FILE: the model needs each position's peak P&L so far and its
P&L 1/3 days ago, but the tracker sheet doesn't store daily history (only entry and exit).
Rather than changing the sheet schema or the existing alert/import scripts, this keeps its
own small history file (hold_close_data/position_pnl_history.json), appended to each day this
runs and committed back to the repo like the other state files in this repo. It also caches
each position's ENTRY-day prices/IV the first time it's seen, so they're only fetched once
per position rather than re-fetched every single day.

This script does not modify func_import.py, CCS_Model_Train_v7.py, CCS_Model_Test_v7.py,
run_daily_test_and_alert.py, or check_telegram_replies.py, and does not change what they do.

Requires these GitHub Actions secrets (all already used elsewhere in this repo):
  POLYGON_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
  GOOGLE_SERVICE_ACCOUNT_JSON, GOOGLE_SHEET_ID
"""

import os
import sys
import glob
import json
import datetime
import requests
import gspread
import joblib
import pandas as pd
from dateutil.easter import easter
from polygon import RESTClient

from hold_close_features import compute_snapshot_features, find_option_contract, get_daily_close, get_stock_close, calculate_iv_and_greeks, MODEL_FEATURES

STATE_PATH = os.path.join("hold_close_data", "position_pnl_history.json")
SHEET_TAB_NAME = "Open Positions"
# Always advise closing once the short call has this many US market days (or fewer) left.
# Days are counted AFTER today, up to and including expiry day: for a normal Friday expiry
# the rule first triggers on the Tuesday (Wed, Thu, Fri = 3).
EXPIRY_CLOSE_TRADING_DAYS = 3


def us_market_holidays(year):
    """Regular full-day NYSE holidays for `year` (valid from 2022). One-off closures, such as a
    national day of mourning, can't be predicted and aren't included."""
    def nth_weekday(month, weekday, n):  # Monday = 0
        first = datetime.date(year, month, 1)
        return first + datetime.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))

    def observed(day):  # Saturday holiday -> Friday, Sunday holiday -> Monday
        return day + datetime.timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))

    june_1 = datetime.date(year, 6, 1)
    memorial_day = june_1 - datetime.timedelta(days=june_1.weekday() or 7)  # last Monday of May
    holidays = {
        nth_weekday(1, 0, 3),                            # Martin Luther King Jr. Day
        nth_weekday(2, 0, 3),                            # Presidents' Day
        easter(year) - datetime.timedelta(days=2),       # Good Friday
        memorial_day,
        observed(datetime.date(year, 6, 19)),            # Juneteenth
        observed(datetime.date(year, 7, 4)),             # Independence Day
        nth_weekday(9, 0, 1),                            # Labor Day
        nth_weekday(11, 3, 4),                           # Thanksgiving
        observed(datetime.date(year, 12, 25)),           # Christmas
    }
    new_year = datetime.date(year, 1, 1)
    if new_year.weekday() != 5:  # NYSE doesn't move a Saturday New Year's Day to Friday
        holidays.add(observed(new_year))
    return holidays


def trading_days_until(today, expiry):
    """Number of US market days after `today`, up to and including `expiry`.
    0 on expiry day itself, and also 0 if expiry has already passed."""
    count, day = 0, today
    while day < expiry:
        day += datetime.timedelta(days=1)
        if day.weekday() < 5 and day not in us_market_holidays(day.year):
            count += 1
    return count


def expiry_text(r, today):
    if datetime.date.fromisoformat(str(r["short_call_expiry"])) < today:
        return "short call expiry date has PASSED"
    days = r["trading_days_left"]
    if days == 0:
        return "no market days left after today before short call expiry"
    return f"{days} market day(s) left to short call expiry"


def find_latest_model(search_root):
    model_matches = sorted(glob.glob(os.path.join(search_root, "**", "hold_close_model__*.joblib"), recursive=True))
    if not model_matches:
        raise FileNotFoundError(f"No hold_close_model__*.joblib found under {search_root}. "
                                 f"Run build_hold_close_dataset.py and train_hold_close_model.py first.")
    model_path = model_matches[-1]
    metadata_path = model_path.replace("hold_close_model__", "hold_close_metadata__").replace(".joblib", ".json")
    with open(metadata_path) as f:
        metadata = json.load(f)
    return joblib.load(model_path), metadata


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            return json.load(f)
    return {}


def save_state(state):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2, default=str)


def get_open_positions(sheet):
    try:
        ws = sheet.worksheet(SHEET_TAB_NAME)
    except gspread.exceptions.WorksheetNotFound:
        return []
    records = ws.get_all_records()
    return [r for r in records if str(r.get("Status", "")).strip().lower() == "open"]


def contract_matches_expiry(option_ticker, expiry):
    """True if a Polygon option ticker is for `expiry`. The ticker ends in YYMMDD, C or P, then
    an 8-digit strike, e.g. O:AAPL261218C00150000."""
    return option_ticker[-15:-9] == expiry.strftime("%y%m%d")


def get_or_init_entry_data(client, state, position_id, record):
    """Fetch and cache entry-day stock price + IV for a position. The cache is only reused once
    all five values are filled in AND both saved contracts match the sheet's expiry dates.
    Otherwise they're looked up again on this run."""
    front_expiry = datetime.date.fromisoformat(str(record["Short Call Expiry"]))
    back_expiry = datetime.date.fromisoformat(str(record["Long Call Expiry"]))
    cached = state.get(position_id, {})
    keys = ("entry_underlying_price", "entry_front_iv", "entry_back_iv", "front_ticker", "back_ticker")
    legs = (("front_ticker", "entry_front_iv", front_expiry), ("back_ticker", "entry_back_iv", back_expiry))
    wrong_legs = [(t, iv) for t, iv, expiry in legs
                  if cached.get(t) and not contract_matches_expiry(cached[t], expiry)]

    if not wrong_legs and all(cached.get(k) is not None for k in keys):
        return tuple(cached[k] for k in keys)

    ticker = record["Ticker"]
    strike = float(record["Strike"])
    entry_date = datetime.date.fromisoformat(str(record["Date Opened"]))

    front_ticker = find_option_contract(client, ticker, strike, front_expiry, "call")
    back_ticker = find_option_contract(client, ticker, strike, back_expiry, "call")
    entry_stock = get_stock_close(client, ticker, entry_date)
    entry_front_price = get_daily_close(client, front_ticker, entry_date) if front_ticker else None
    entry_back_price = get_daily_close(client, back_ticker, entry_date) if back_ticker else None

    entry_front_iv = entry_back_iv = None
    if entry_stock and entry_front_price:
        front_T = max((front_expiry - entry_date).days, 0) / 365
        entry_front_iv = calculate_iv_and_greeks(entry_stock, strike, front_T, entry_front_price, "c")["implied_volatility"]
    if entry_stock and entry_back_price:
        back_T = max((back_expiry - entry_date).days, 0) / 365
        entry_back_iv = calculate_iv_and_greeks(entry_stock, strike, back_T, entry_back_price, "c")["implied_volatility"]

    fetched = dict(zip(keys, (entry_stock, entry_front_iv, entry_back_iv, front_ticker, back_ticker)))

    # Only change the cache after the lookups above have run without raising.
    entry = state.setdefault(position_id, {})
    if wrong_legs:
        # A saved contract doesn't match the sheet: drop it and its IV, plus the P&L history,
        # which was calculated from the wrong contract's prices.
        for ticker_key, iv_key in wrong_legs:
            entry[ticker_key] = entry[iv_key] = None
        entry.pop("history", None)
    for key, value in fetched.items():
        # A blank result never overwrites a good value saved earlier.
        if value is not None or entry.get(key) is None:
            entry[key] = value
    return tuple(entry[k] for k in keys)


def fmt_money(value):
    """Signed dollar amount, e.g. +$123.45 / -$12.30 (plain f"${-12.3:.2f}" gives "$-12.30")."""
    sign = "-" if value < 0 else "+"
    return f"{sign}${abs(value):,.2f}"


def format_recommendations_message(recommendations, skipped=None, today=None):
    """The daily digest: EVERY open position, one line each, grouped into close / keep /
    couldn't assess (with a short reason). Positions flagged for closing ALSO get their own
    detailed alert (format_close_alert_message)."""
    skipped = skipped or []
    today = today or datetime.date.today()
    total = len(recommendations) + len(skipped)
    if total == 0:
        return "📋 <b>Hold/Close Check</b>\n\nNo open positions to check today."

    close_recs = [r for r in recommendations if r["recommend_close"]]
    hold_recs = [r for r in recommendations if not r["recommend_close"]]

    lines = [f"📋 <b>Hold/Close Check — {total} open position(s)</b>\n"]

    if close_recs:
        lines.append(f"⚠️ <b>Consider closing ({len(close_recs)}) — details in the alert below:</b>")
        for r in close_recs:
            strike_text = f"strike ${r['strike']:.2f}" if r["strike"] is not None else "strike ?"
            details = []
            if r["forced_by_expiry"]:
                details.append(f"⏰ EXPIRY RULE: {expiry_text(r, today)}")
            details.append(f"current P&L {fmt_money(r['mtm_pnl'])}" if r["mtm_pnl"] is not None
                           else "current P&L unavailable")
            details.append(f"close confidence {r['close_probability']:.0%}"
                           if r["close_probability"] is not None else "no model score")
            lines.append(
                f"• {r['ticker']} {strike_text} (expiry {r['short_call_expiry']}) — " + ", ".join(details)
            )
        lines.append("")

    if hold_recs:
        lines.append(f"✅ <b>Keep holding ({len(hold_recs)}):</b>")
        for r in hold_recs:
            lines.append(
                f"• {r['ticker']} strike ${r['strike']:.2f} (expiry {r['short_call_expiry']}) — "
                f"current P&L {fmt_money(r['mtm_pnl'])}, close confidence {r['close_probability']:.0%}"
            )
        lines.append("")

    if skipped:
        lines.append(f"❓ <b>Couldn't assess ({len(skipped)}) — no recommendation today:</b>")
        for s in skipped:
            strike_text = f"strike ${s['strike']:.2f}" if s["strike"] is not None else "strike ?"
            lines.append(f"• {s['ticker']} {strike_text} (expiry {s['short_call_expiry']}) — {s['reason']}")

    return "\n".join(lines).rstrip()


def format_close_alert_message(close_recs, today):
    """A dedicated alert, sent ONLY on days at least one position is flagged to close, with
    what you need to act on it: the confidence, what closing right now would pay out, the
    resulting profit, and a ready-to-send "closed ..." reply for the tracker.

    Figures use today's closing-bar prices (same basis the model was trained on and the same
    convention as func_import.py), not live bid/ask, so real fills will differ a little."""
    if not close_recs:
        return None

    # Expiry-rule positions first (most urgent first), then model-only ones, most confident first
    close_recs = sorted(close_recs, key=lambda r: (
        not r["forced_by_expiry"],
        r["trading_days_left"] if r["forced_by_expiry"] else 0,
        -(r["close_probability"] or 0),
    ))

    blocks = [f"🚨 <b>CLOSE ALERT — {today.isoformat()}</b>\n"
              f"{len(close_recs)} position(s) to close today:"]

    for i, r in enumerate(close_recs, start=1):
        if r["forced_by_expiry"]:
            reason = "Expiry rule"
        else:
            reason = "Lock in profit" if r["mtm_pnl"] > 0 else "Limit the loss"
        strike_text = f"strike ${r['strike']:.2f}" if r["strike"] is not None else "strike ?"
        lines = [f"<b>{i}. {r['ticker']}</b> — {strike_text}  ({reason})"]

        if r["forced_by_expiry"]:
            lines.append(f"   ⏰ <b>MUST CLOSE: {expiry_text(r, today)}</b>")

        if r["close_probability"] is None:
            lines.append(f"   No model score: {r['unscored_reason']}")
        else:
            disagrees = "" if r["model_recommend_close"] else " (model alone would keep holding)"
            lines.append(f"   Close confidence: <b>{r['close_probability']:.0%}</b>{disagrees}")

        if r["mtm_pnl"] is None:
            lines.append("   Cashflow and profit unavailable: check live prices with your broker")
        else:
            lines.append(f"   Cashflow if closed now: <b>{fmt_money(r['exit_cashflow_today'])}</b>"
                         f" (sell long call, buy back short call)")
            lines.append(f"   Expected profit: <b>{fmt_money(r['mtm_pnl'])}</b>"
                         f" (entry cashflow {fmt_money(r['entry_cashflow'])})")

        lines.append(f"   Short call expiry: {r['short_call_expiry']}  |  Long call expiry: {r['long_call_expiry']}")

        if r["days_held"] is not None:
            # Only mention the peak if the position has actually been in profit; "peak: -$45" is noise.
            # (It's the best P&L seen on days this check ran, so it can understate the true intraday peak.)
            peak_text = f"  |  Peak P&L seen: {fmt_money(r['peak_mtm_pnl'])}" if r["peak_mtm_pnl"] > 0 else ""
            lines.append(f"   Opened {r['date_opened']} ({r['days_held']} days ago){peak_text}")

        strike_cmd = f"{r['strike']:g}" if r["strike"] is not None else "STRIKE"
        profit_cmd = f"{r['mtm_pnl']:.2f}" if r["mtm_pnl"] is not None else "PROFIT"
        lines.append(f"   Once closed, reply: <code>closed {strike_cmd} {r['ticker']} {profit_cmd}</code>"
                     f" (swap in your actual profit)")
        blocks.append("\n".join(lines))

    blocks.append("<i>Any prices shown are today's closing prices; actual fills will differ.</i>")
    return "\n\n".join(blocks)


def send_telegram_message(bot_token, chat_id, text):
    """Send `text`, splitting on blank lines into chunks under Telegram's 4096-char cap
    (splitting on message-block boundaries rather than mid-text, so HTML tags never get cut)."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    max_len = 3500
    chunks, current = [], ""
    for block in text.split("\n\n"):
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > max_len and current:
            chunks.append(current)
            current = block
        else:
            current = candidate
    if current:
        chunks.append(current)

    for chunk in chunks:
        resp = requests.post(url, data={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"})
        if resp.status_code != 200:
            print(f"WARNING: Telegram send failed ({resp.status_code}): {resp.text}")


def describe_missing_features(missing_features):
    """Short, plain-English reason a position couldn't be scored, from the model features that
    came out empty. The 1-day / 3-day P&L change features can never be empty (hold_close_features
    sets them to 0.0 when there isn't enough history yet), so the causes that really occur are:
      - today's implied volatility couldn't be solved for a leg (front_iv / back_iv, and the greeks
        derived with it, e.g. front_theta) — usually a stale or illiquid closing price;
      - the entry-day IV was never saved (front_iv_change / back_iv_change empty while today's IV is fine);
      - entry cashflow is zero/missing (mtm_pnl_pct_of_debit);
      - no entry-day stock price (underlying_move_pct)."""
    missing = set(missing_features)
    front_failed = bool(missing & {"front_iv", "front_theta"})
    back_failed = bool(missing & {"back_iv", "back_theta"})
    reasons = []
    if front_failed and back_failed:
        reasons.append("couldn't solve implied volatility for either call from today's prices (stale or illiquid closes)")
    elif front_failed:
        reasons.append("couldn't solve implied volatility for the short call from today's price (stale or illiquid close)")
    elif back_failed:
        reasons.append("couldn't solve implied volatility for the long call from today's price (stale or illiquid close)")
    if (("front_iv_change" in missing and not front_failed) or ("back_iv_change" in missing and not back_failed)):
        reasons.append("no entry-day implied volatility on record")
    if "mtm_pnl_pct_of_debit" in missing:
        reasons.append("entry cashflow is zero or missing")
    if "underlying_move_pct" in missing:
        reasons.append("no entry-day stock price")

    explained = {"front_iv", "front_theta", "back_iv", "back_theta", "front_iv_change", "back_iv_change",
                 "mtm_pnl_pct_of_debit", "underlying_move_pct"}
    other = sorted(missing - explained)
    if other:
        reasons.append("missing data: " + ", ".join(other))
    return "; ".join(reasons) if reasons else "missing model inputs"


def check_open_positions(polygon_api_key, sheet, pipeline, metadata, state, today=None):
    """Core logic, kept separate from main() so it's testable without real API calls. Returns
    (recommendations list, skipped list, updated state). Every open row ends up in exactly one
    of the first two lists; `skipped` entries carry a short plain-English `reason`. Rows caught
    by the expiry rule always go in recommendations, with None for anything unavailable."""
    today = today or datetime.date.today()
    client = RESTClient(polygon_api_key, retries=5)
    features_needed = metadata["features"]

    open_positions = get_open_positions(sheet)
    recommendations = []
    skipped = []

    for record in open_positions:
        # Expiry rule: worked out first, from the expiry date alone, so that nothing which fails
        # further down can stop the close advice.
        try:
            trading_days_left = trading_days_until(
                today, datetime.date.fromisoformat(str(record["Short Call Expiry"])))
        except (KeyError, TypeError, ValueError):
            trading_days_left = None
        forced_by_expiry = (trading_days_left is not None
                            and trading_days_left <= EXPIRY_CLOSE_TRADING_DAYS)

        def skip(reason, pnl_details=None):
            print(f"  WARNING: {record.get('Ticker')} {record.get('Strike')} — {reason}; skipping.")
            try:
                strike_val = float(record.get("Strike"))
            except (TypeError, ValueError):
                strike_val = None
            entry = {
                "ticker": record.get("Ticker"), "strike": strike_val,
                "short_call_expiry": record.get("Short Call Expiry"),
            }
            if not forced_by_expiry:
                skipped.append({**entry, "reason": reason})
                return
            recommendations.append({
                **entry, "recommend_close": True, "forced_by_expiry": True,
                "trading_days_left": trading_days_left, "unscored_reason": reason,
                "close_probability": None, "model_recommend_close": None,
                "long_call_expiry": record.get("Long Call Expiry"),
                "mtm_pnl": None, "date_opened": None, "days_held": None, "entry_cashflow": None,
                "exit_cashflow_today": None, "peak_mtm_pnl": None,
                **(pnl_details or {}),
            })

        try:
            ticker = record["Ticker"]
            strike = float(record["Strike"])
            entry_date = datetime.date.fromisoformat(str(record["Date Opened"]))
            front_expiry = datetime.date.fromisoformat(str(record["Short Call Expiry"]))
            back_expiry = datetime.date.fromisoformat(str(record["Long Call Expiry"]))
            entry_cashflow = float(record["Entry Cashflow"])
        except (KeyError, TypeError, ValueError):
            skip("sheet row has a missing or invalid date, strike or cashflow")
            continue
        position_id = f"{ticker}|{entry_date.isoformat()}|{strike}"

        try:
            entry_stock, entry_front_iv, entry_back_iv, front_ticker, back_ticker = get_or_init_entry_data(
                client, state, position_id, record)
        except Exception as e:
            skip(f"entry-data lookup failed ({type(e).__name__})")
            continue
        if front_ticker is None or back_ticker is None:
            skip("couldn't find the option contracts on Polygon")
            continue
        if entry_stock is None:
            skip("no stock price found for the entry date")
            continue

        try:
            stock_today = get_stock_close(client, ticker, today)
            front_today = get_daily_close(client, front_ticker, today)
            back_today = get_daily_close(client, back_ticker, today)
        except Exception as e:
            skip(f"today's price lookup failed ({type(e).__name__})")
            continue
        missing_prices = [name for name, val in [("stock", stock_today), ("short call", front_today),
                                                 ("long call", back_today)] if val is None]
        if missing_prices:
            skip("no price today for the " + " and ".join(missing_prices) + " (not traded or no data yet)")
            continue

        # Only EARLIER dates count as history. If this check already ran earlier today (a manual
        # re-run, or a delayed schedule firing twice), today's previous reading must not become
        # "1 day ago" or inflate the peak — and it gets overwritten below rather than appended to.
        # The same pass also collapses any duplicate dates already in the file (e.g. two readings
        # for 2026-10-23 from a double run): the LATER reading for a date wins, order is preserved.
        today_key = today.isoformat()
        by_date = {}
        for h in state[position_id].get("history", []):
            by_date[h["date"]] = h
        history = [h for d, h in by_date.items() if d != today_key]
        peak_so_far = max([entry_cashflow] + [h["mtm_pnl"] for h in history]) if history else entry_cashflow
        mtm_1d_ago = history[-1]["mtm_pnl"] if len(history) >= 1 else None
        mtm_3d_ago = history[-3]["mtm_pnl"] if len(history) >= 3 else None

        feats = compute_snapshot_features(
            snapshot_date=today, entry_date=entry_date, front_expiry=front_expiry, back_expiry=back_expiry,
            strike=strike, entry_cashflow=entry_cashflow, entry_underlying_price=entry_stock,
            entry_front_iv=entry_front_iv, entry_back_iv=entry_back_iv,
            stock_price_today=stock_today, front_price_today=front_today, back_price_today=back_today,
            peak_mtm_pnl_so_far=peak_so_far, mtm_pnl_1d_ago=mtm_1d_ago, mtm_pnl_3d_ago=mtm_3d_ago,
        )

        if feats["mtm_pnl"] is None:
            skip("couldn't calculate today's P&L from the prices")
            continue

        # One entry per date: earlier dates are kept, any previous reading for today is replaced.
        state[position_id]["history"] = history + [{"date": today_key, "mtm_pnl": feats["mtm_pnl"]}]

        # Extra detail for the close alert (none of this feeds the model):
        pnl_details = {
            "mtm_pnl": feats["mtm_pnl"],
            "date_opened": entry_date.isoformat(),
            "days_held": feats["days_held"],
            "entry_cashflow": entry_cashflow,
            # What closing right now would pay out — same formula as func_import's Day_2_Cashflow
            # and compute_snapshot_features' mtm calculation: sell the long (back) call, buy back
            # the short (front) call. Expected profit (mtm_pnl) = entry_cashflow + this.
            "exit_cashflow_today": round(100 * (back_today - front_today), 2),
            "peak_mtm_pnl": feats["peak_mtm_pnl_so_far"],
        }

        row_df = pd.DataFrame([{f: feats.get(f) for f in features_needed}])
        if row_df.isna().any(axis=None):
            missing_features = [f for f in features_needed if pd.isna(row_df[f].iloc[0])]
            skip(describe_missing_features(missing_features), pnl_details)
            continue

        close_probability = pipeline.predict_proba(row_df[features_needed])[0, 1]
        model_recommend_close = bool(close_probability > 0.5)
        recommendations.append({
            "ticker": ticker, "strike": strike, "short_call_expiry": record["Short Call Expiry"],
            "long_call_expiry": record["Long Call Expiry"],
            "close_probability": float(close_probability),
            "model_recommend_close": model_recommend_close,
            "forced_by_expiry": forced_by_expiry,
            "trading_days_left": trading_days_left,
            "recommend_close": model_recommend_close or forced_by_expiry,
            **pnl_details,
        })

    return recommendations, skipped, state


def main():
    polygon_api_key = os.environ.get("POLYGON_API_KEY")
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    service_account_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    sheet_id = os.environ.get("GOOGLE_SHEET_ID")

    missing = [name for name, val in [
        ("POLYGON_API_KEY", polygon_api_key), ("TELEGRAM_BOT_TOKEN", bot_token),
        ("TELEGRAM_CHAT_ID", chat_id), ("GOOGLE_SERVICE_ACCOUNT_JSON", service_account_json),
        ("GOOGLE_SHEET_ID", sheet_id),
    ] if not val]
    if missing:
        print(f"ERROR: missing environment variable(s): {', '.join(missing)}")
        sys.exit(1)

    search_root = os.getcwd()
    pipeline, metadata = find_latest_model(search_root)
    print(f"Using model: {metadata['timestamp']} (features: {metadata['features']})")

    gc = gspread.service_account_from_dict(json.loads(service_account_json))
    sheet = gc.open_by_key(sheet_id)

    today = datetime.date.today()
    state = load_state()
    recommendations, skipped, state = check_open_positions(polygon_api_key, sheet, pipeline, metadata, state,
                                                           today=today)
    save_state(state)

    close_recs = [r for r in recommendations if r["recommend_close"]]
    scored_count = sum(r["close_probability"] is not None for r in recommendations)
    forced_count = sum(r["forced_by_expiry"] for r in recommendations)

    # Wrapped so a Telegram/formatting problem can't make the script exit non-zero — the
    # position history was already saved above, and a failed run could skip the workflow's
    # commit step and lose a day of history.
    try:
        # 1. The daily digest (every open position, one line each)
        send_telegram_message(bot_token, chat_id, format_recommendations_message(recommendations, skipped, today))

        # 2. A separate, detailed alert — only on days something should be closed. Sent last so
        #    it's the message you see at the bottom of the chat.
        close_alert = format_close_alert_message(close_recs, today)
        if close_alert:
            send_telegram_message(bot_token, chat_id, close_alert)
    except Exception as e:
        print(f"WARNING: Telegram message failed, but position history was saved. Error: {e}")

    print(f"Checked {len(recommendations) + len(skipped)} open position(s): "
          f"{scored_count} scored by the model, {len(close_recs)} recommended for closing "
          f"({forced_count} by the expiry rule), {len(skipped)} could not be assessed.")


if __name__ == "__main__":
    main()
