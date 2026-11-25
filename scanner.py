
import os
import json
import io
import time
import requests
import pandas as pd
import yfinance as yf

with open("config.json", "r") as f:
    CFG = json.load(f)

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
EMAS = sorted(CFG["ema_periods"])
RSI_PERIOD = CFG["rsi_period"]
VOLUME_PERIOD = CFG["volume_average_period"]


def telegram(message):
    if not TOKEN or not CHAT_ID:
        print("Telegram credentials missing")
        return
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={"chat_id": CHAT_ID, "text": message},
        timeout=30
    )
    response.raise_for_status()


def get_symbols():
    url = (
        "https://niftyindices.com/"
        "IndexConstituent/ind_nifty500list.csv"
    )
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=40
    )
    response.raise_for_status()
    df = pd.read_csv(io.BytesIO(response.content))
    df.columns = df.columns.str.strip()
    if "Symbol" not in df.columns:
        raise ValueError("Symbol column missing")
    symbols = df["Symbol"].dropna().astype(str).tolist()
    if len(symbols) < 400:
        raise ValueError("Incomplete Nifty 500 list")
    return list(dict.fromkeys(symbols))


def indicators(df):
    close = df["Close"]
    for period in EMAS:
        df[f"EMA{period}"] = close.ewm(
            span=period, adjust=False
        ).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / RSI_PERIOD,
        adjust=False,
        min_periods=RSI_PERIOD
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[
        (avg_loss == 0) & (avg_gain > 0), "RSI"
    ] = 100
    df.loc[
        (avg_loss == 0) & (avg_gain == 0), "RSI"
    ] = 50

    df["AVG_VOL"] = df["Volume"].rolling(
        VOLUME_PERIOD
    ).mean().shift(1)
    return df


def volume_label(ratio):
    if ratio >= CFG["volume_strong_ratio"]:
        return "STRONG"
    if ratio >= CFG["volume_good_ratio"]:
        return "GOOD"
    if ratio >= 1:
        return "NORMAL"
    return "WEAK"


def patterns(df, i):
    a = df.iloc[i]
    b = df.iloc[i - 1]
    found = []

    bullish = a["Close"] > a["Open"]
    bearish = a["Close"] < a["Open"]
    prev_bull = b["Close"] > b["Open"]
    prev_bear = b["Close"] < b["Open"]

    body = abs(a["Close"] - a["Open"])
    lower = min(a["Open"], a["Close"]) - a["Low"]
    upper = a["High"] - max(a["Open"], a["Close"])

    if bullish and prev_bear:
        if a["Open"] <= b["Close"] and a["Close"] >= b["Open"]:
            found.append("Bullish Engulfing")

    if bearish and prev_bull:
        if a["Open"] >= b["Close"] and a["Close"] <= b["Open"]:
            found.append("Bearish Engulfing")

    if body > 0 and lower >= 2 * body and upper <= body:
        found.append("Hammer-shaped Candle")

    if body > 0 and upper >= 2 * body and lower <= body:
        found.append("Inverted Hammer-shaped Candle")

    if i >= 2:
        c = df.iloc[i - 2]
        midpoint = (c["Open"] + c["Close"]) / 2
        small_middle = abs(
            b["Close"] - b["Open"]
        ) < abs(c["Close"] - c["Open"]) * 0.5

        if c["Close"] < c["Open"] and small_middle:
            if bullish and a["Close"] > midpoint:
                found.append("Morning Star-like")

        if c["Close"] > c["Open"] and small_middle:
            if bearish and a["Close"] < midpoint:
                found.append("Evening Star-like")

    return found


def analyze(symbol, df):
    if df is None or len(df) < 230:
        return []

    df = df.copy().dropna(
        subset=["Open", "High", "Low", "Close", "Volume"]
    )
    if len(df) < 230:
        return []

    df = indicators(df)
    latest = df.iloc[-1]
    previous = df.iloc[-2]

    if pd.isna(latest["RSI"]) or pd.isna(latest["AVG_VOL"]):
        return []

    rsi = float(latest["RSI"])
    price = float(latest["Close"])
    avgvol = float(latest["AVG_VOL"])
    ratio = float(latest["Volume"]) / avgvol if avgvol > 0 else 0

    bull_ok = CFG["bullish_rsi_min"] <= rsi <= CFG["bullish_rsi_max"]
    bear_ok = CFG["bearish_rsi_min"] <= rsi <= CFG["bearish_rsi_max"]

    events = []

    for x in range(len(EMAS)):
        for y in range(x + 1, len(EMAS)):
            fast = EMAS[x]
            slow = EMAS[y]
            f = f"EMA{fast}"
            s = f"EMA{slow}"

            if previous[f] <= previous[s] and latest[f] > latest[s]:
                events.append(("BULLISH", f"{fast}/{slow} crossover"))

            if previous[f] >= previous[s] and latest[f] < latest[s]:
                events.append(("BEARISH", f"{fast}/{slow} crossover"))

    values = [latest[f"EMA{p}"] for p in EMAS]
    if all(values[i] > values[i + 1] for i in range(len(values) - 1)):
        events.append(("BULLISH", "Full EMA bullish alignment"))

    if all(values[i] < values[i + 1] for i in range(len(values) - 1)):
        events.append(("BEARISH", "Full EMA bearish alignment"))

    recent = df.iloc[-21:-1]
    if price > recent["High"].max():
        events.append(("BULLISH", "20-day breakout"))

    if price < recent["Low"].min():
        events.append(("BEARISH", "20-day breakdown"))

    detected = patterns(df, len(df) - 1)
    for pattern in detected:
        if pattern in ("Bullish Engulfing", "Morning Star-like"):
            events.append(("BULLISH", pattern))
        elif pattern in ("Bearish Engulfing", "Evening Star-like"):
            events.append(("BEARISH", pattern))
        else:
            events.append(("NEUTRAL", pattern))

    messages = []
    for direction, event in events:
        qualified = (
            bull_ok if direction == "BULLISH"
            else bear_ok if direction == "BEARISH"
            else False
        )

        status = "SETUP" if qualified else "WATCH / RSI NOT QUALIFIED"
        atr = (
            pd.concat([
                df["High"] - df["Low"],
                (df["High"] - df["Close"].shift()).abs(),
                (df["Low"] - df["Close"].shift()).abs()
            ], axis=1)
            .max(axis=1)
            .rolling(14)
            .mean()
            .iloc[-1]
        )

        if pd.isna(atr) or atr <= 0:
            continue

        stop = price - 1.5 * atr if direction == "BULLISH" else price + 1.5 * atr
        target = price + 3 * atr if direction == "BULLISH" else price - 3 * atr

        messages.append(
            f"{symbol} | {direction}\n"
            f"Signal: {event}\n"
            f"Status: {status}\n"
            f"Close: Rs {price:.2f}\n"
            f"RSI: {rsi:.1f}\n"
            f"Volume: {ratio:.2f}x ({volume_label(ratio)})\n"
            f"Illustrative SL: Rs {stop:.2f}\n"
            f"Illustrative Target: Rs {target:.2f}\n"
            f"Risk/Reward: 1:2\n"
            f"Daily close data; not an execution order."
        )

    return messages


def main():
    symbols = get_symbols()
    print(f"Scanning {len(symbols)} Nifty 500 stocks")

    all_alerts = []
    failures = []

    for start in range(0, len(symbols), 25):
        batch = symbols[start:start + 25]
        tickers = [s + ".NS" for s in batch]

        try:
            data = yf.download(
                tickers,
                period="2y",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                threads=False,
                progress=False
            )

            for symbol, ticker in zip(batch, tickers):
                try:
                    stock = data[ticker].copy()
                    alerts = analyze(symbol, stock)
                    all_alerts.extend(alerts)
                except Exception as exc:
                    failures.append(symbol)
                    print(symbol, str(exc))
        except Exception as exc:
            failures.extend(batch)
            print("Batch failed:", str(exc))

        time.sleep(2)

    unique = list(dict.fromkeys(all_alerts))
    print(f"Signals: {len(unique)}; failures: {len(failures)}")

    header = (
        "NIFTY 500 DAILY SCANNER\n"
        f"Stocks: {len(symbols)}\n"
        f"Signals: {len(unique)}\n"
        f"Data failures: {len(failures)}\n"
        "Signals based on latest available daily candles."
    )
    telegram(header)

    for start in range(0, len(unique), 8):
        message = "\n\n".join(unique[start:start + 8])
        telegram(message)
        time.sleep(1)

    if failures:
        telegram(
            f"Warning: {len(failures)} symbols could not be analyzed. "
            "Results may be incomplete."
        )


if __name__ == "__main__":
    main()
