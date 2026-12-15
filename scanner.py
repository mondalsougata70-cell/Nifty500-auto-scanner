
import os
import io
import json
import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime
from zoneinfo import ZoneInfo

with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
EMAS = [5, 10, 20, 50, 200]
MAX_ALERTS = 10
MIN_SCORE = 6
CAPITAL = 20000
RISK_PERCENT = 1
MIN_HISTORY = 230
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


class TelegramDeliveryError(RuntimeError):
    pass


def send_telegram(message):
    if not TOKEN or not CHAT_ID:
        raise TelegramDeliveryError("Telegram credentials missing")
    # Never print the request URL: it contains the bot token.
    for attempt in range(4):
        delay = 2 ** (attempt + 1)
        try:
            response = requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": message[:4000]},
                timeout=30
            )
        except requests.RequestException:
            if attempt == 3:
                raise TelegramDeliveryError("Telegram network error after retries") from None
        else:
            if response.status_code == 200:
                try:
                    if response.json().get("ok") is True:
                        return
                except ValueError:
                    pass
                raise TelegramDeliveryError("Telegram did not acknowledge delivery")
            if response.status_code == 429:
                try:
                    delay = max(delay, min(90, int(response.json().get("parameters", {}).get("retry_after", delay))))
                except (ValueError, TypeError):
                    pass
            elif response.status_code < 500:
                raise TelegramDeliveryError(f"Telegram HTTP {response.status_code}")
            if attempt == 3:
                raise TelegramDeliveryError(f"Telegram HTTP {response.status_code} after retries")
        print(f"Telegram retry {attempt + 1}/3", flush=True)
        time.sleep(delay)

def get_symbols():
    url = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=45
    )
    response.raise_for_status()
    data = pd.read_csv(io.BytesIO(response.content))
    data.columns = data.columns.str.strip()
    if "Symbol" not in data.columns:
        raise ValueError("Symbol column missing")
    symbols = list(dict.fromkeys(
        data["Symbol"].dropna().astype(str).str.strip().tolist()
    ))
    if not 450 <= len(symbols) <= 550:
        raise ValueError(
            f"Unexpected constituent count: {len(symbols)}"
        )
    return symbols


def add_indicators(df):
    df = df.copy()
    for n in EMAS:
        df[f"EMA{n}"] = df["Close"].ewm(
            span=n,
            adjust=False
        ).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()
    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(
        0, float("nan")
    )
    df["RSI"] = 100 - 100 / (1 + rs)
    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100
    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "RSI"
    ] = 50

    df["AVG_VOL"] = (
        df["Volume"].rolling(20).mean().shift(1)
    )

    previous_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["HIGH20"] = (
        df["High"].shift(1).rolling(20).max()
    )
    df["LOW20"] = (
        df["Low"].shift(1).rolling(20).min()
    )
    return df


def candle_pattern(df, i):
    a = df.iloc[i]
    b = df.iloc[i-1]

    body = abs(a["Close"] - a["Open"])
    lower = min(a["Open"], a["Close"]) - a["Low"]
    upper = a["High"] - max(a["Open"], a["Close"])

    bullish = []
    bearish = []

    if (
        a["Close"] > a["Open"]
        and b["Close"] < b["Open"]
        and a["Open"] <= b["Close"]
        and a["Close"] >= b["Open"]
    ):
        bullish.append("Bullish Engulfing")

    if (
        a["Close"] < a["Open"]
        and b["Close"] > b["Open"]
        and a["Open"] >= b["Close"]
        and a["Close"] <= b["Open"]
    ):
        bearish.append("Bearish Engulfing")

    if (
        body > 0
        and lower >= 2 * body
        and upper <= body
        and a["Close"] > a["Open"]
    ):
        bullish.append("Bullish Hammer")

    if (
        body > 0
        and upper >= 2 * body
        and lower <= body
        and a["Close"] < a["Open"]
    ):
        bearish.append("Bearish Shooting Star")

    return bullish, bearish


def analyze(symbol, raw):
    if raw is None:
        return None

    df = raw.dropna(subset=OHLCV).copy()
    if len(df) < MIN_HISTORY:
        return None

    df = add_indicators(df)
    a = df.iloc[-1]

    if any(
        pd.isna(a[k])
        for k in [
            "RSI", "ATR", "AVG_VOL",
            "HIGH20", "LOW20"
        ]
    ):
        return None

    price = float(a["Close"])
    rsi = float(a["RSI"])
    atr = float(a["ATR"])

    if price <= 0 or atr <= 0:
        return None

    avg_volume = float(a["AVG_VOL"])
    volume_ratio = (
        float(a["Volume"]) / avg_volume
        if avg_volume > 0 else 0
    )

    bullish = []
    bearish = []

    for x in range(len(EMAS)):
        for y in range(x + 1, len(EMAS)):
            fast = EMAS[x]
            slow = EMAS[y]
            f = f"EMA{fast}"
            s = f"EMA{slow}"

            for days_ago in range(4):
                i = len(df) - 1 - days_ago
                current = df.iloc[i]
                previous = df.iloc[i-1]

                bull_cross = (
                    previous[f] <= previous[s]
                    and current[f] > current[s]
                )
                bear_cross = (
                    previous[f] >= previous[s]
                    and current[f] < current[s]
                )

                if bull_cross and a[f] > a[s]:
                    if days_ago == 0:
                        bullish.append(
                            f"EMA {fast}/{slow} bullish crossover"
                        )
                    else:
                        patterns, _ = candle_pattern(
                            df, len(df)-1
                        )
                        if patterns:
                            bullish.append(
                                f"EMA {fast}/{slow} cross "
                                f"{days_ago} days ago"
                            )

                if bear_cross and a[f] < a[s]:
                    if days_ago == 0:
                        bearish.append(
                            f"EMA {fast}/{slow} bearish crossover"
                        )
                    else:
                        _, patterns = candle_pattern(
                            df, len(df)-1
                        )
                        if patterns:
                            bearish.append(
                                f"EMA {fast}/{slow} cross "
                                f"{days_ago} days ago"
                            )

    ema_values = [
        float(a[f"EMA{n}"])
        for n in EMAS
    ]

    bull_aligned = all(
        ema_values[i] > ema_values[i+1]
        for i in range(len(EMAS)-1)
    )
    bear_aligned = all(
        ema_values[i] < ema_values[i+1]
        for i in range(len(EMAS)-1)
    )

    if price > float(a["HIGH20"]):
        bullish.append("20-day breakout")

    if price < float(a["LOW20"]):
        bearish.append("20-day breakdown")

    bull_patterns, bear_patterns = candle_pattern(
        df, len(df)-1
    )

    if bullish:
        bullish.extend(bull_patterns)
    if bearish:
        bearish.extend(bear_patterns)

    candidates = []

    if bullish and 55 <= rsi <= 75:
        score = 0
        if any("cross" in s for s in bullish):
            score += 3
        if "20-day breakout" in bullish:
            score += 3
        if bull_aligned:
            score += 2
        if volume_ratio >= 1.5:
            score += 2
        elif volume_ratio >= 1.2:
            score += 1
        if bull_patterns:
            score += 1
        candidates.append(
            ("BULLISH", score, bullish)
        )

    if bearish and 25 <= rsi <= 45:
        score = 0
        if any("cross" in s for s in bearish):
            score += 3
        if "20-day breakdown" in bearish:
            score += 3
        if bear_aligned:
            score += 2
        if volume_ratio >= 1.5:
            score += 2
        elif volume_ratio >= 1.2:
            score += 1
        if bear_patterns:
            score += 1
        candidates.append(
            ("BEARISH", score, bearish)
        )

    if not candidates:
        return None

    direction, score, reasons = max(
        candidates,
        key=lambda item: item[1]
    )

    if score < MIN_SCORE:
        return None

    risk_distance = 1.5 * atr

    if direction == "BULLISH":
        stop = price - risk_distance
        target = price + 2 * risk_distance
    else:
        stop = price + risk_distance
        target = price - 2 * risk_distance

    if stop <= 0 or target <= 0:
        return None

    risk_budget = CAPITAL * RISK_PERCENT / 100
    quantity = int(risk_budget / risk_distance)

    if direction == "BULLISH":
        quantity = min(
            quantity,
            int(CAPITAL / price)
        )

    return {
        "symbol": symbol,
        "direction": direction,
        "score": score,
        "reasons": list(dict.fromkeys(reasons))[:4],
        "price": price,
        "stop": stop,
        "target": target,
        "rsi": rsi,
        "volume": volume_ratio,
        "quantity": max(quantity, 0),
        "date": str(df.index[-1].date())
    }


def main():
    now = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )
    for attempt in range(3):
        try:
            symbols = get_symbols()
            break
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError("Constituent download failed after retries") from None
            print(f"Constituent download retry {attempt + 1}/2: {type(exc).__name__}", flush=True)
            time.sleep(5 * (attempt + 1))
    results = []
    download_failures = []
    short_history = []
    analyzed = 0

    print(
        f"Scanning {len(symbols)} constituents",
        flush=True
    )

    for start in range(0, len(symbols), 25):
        batch = symbols[start:start+25]
        tickers = [
            s + ".NS"
            for s in batch
        ]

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

            for symbol, ticker in zip(
                batch, tickers
            ):
                try:
                    stock = data[ticker].copy()

                    if stock.empty:
                        download_failures.append(
                            (symbol, "Empty download")
                        )
                        print(
                            f"DOWNLOAD_FAILURE: {symbol} "
                            f"| Empty download",
                            flush=True
                        )
                        continue

                    valid = stock.dropna(
                        subset=OHLCV
                    )
                    valid_rows = len(valid)

                    if valid_rows < MIN_HISTORY:
                        short_history.append(
                            (symbol, valid_rows)
                        )
                        print(
                            f"SHORT_HISTORY: {symbol} "
                            f"| {valid_rows} rows",
                            flush=True
                        )
                        continue

                    analyzed += 1
                    result = analyze(symbol, valid)

                    if result:
                        results.append(result)

                except Exception as exc:
                    download_failures.append(
                        (
                            symbol,
                            f"{type(exc).__name__}: {exc}"
                        )
                    )
                    print(
                        f"DOWNLOAD_FAILURE: {symbol} "
                        f"| {type(exc).__name__}: {exc}",
                        flush=True
                    )

        except Exception as exc:
            print(
                f"BATCH_FAILURE: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )

            for symbol in batch:
                download_failures.append(
                    (symbol, "Batch download failed")
                )
                print(
                    f"DOWNLOAD_FAILURE: {symbol} "
                    f"| Batch download failed",
                    flush=True
                )

        time.sleep(2)

    print(
        "\n===== DATA QUALITY REPORT =====",
        flush=True
    )
    print(
        f"Download failures: {len(download_failures)}",
        flush=True
    )

    for symbol, reason in download_failures:
        print(
            f"DOWNLOAD_FAILURE: {symbol} | {reason}",
            flush=True
        )

    print(
        f"Short history: {len(short_history)}",
        flush=True
    )

    for symbol, rows in short_history:
        print(
            f"SHORT_HISTORY: {symbol} | {rows} rows",
            flush=True
        )

    print(
        "===== END DATA QUALITY REPORT =====\n",
        flush=True
    )

    results.sort(
        key=lambda x: (
            x["score"],
            x["volume"]
        ),
        reverse=True
    )

    selected = results[:MAX_ALERTS]

    summary = "\n".join([
        "📊 NIFTY 500 SWING SCANNER",
        f"🕒 Run: {now:%d-%m-%Y %I:%M %p} IST",
        f"Constituents: {len(symbols)}",
        f"Analyzed: {analyzed}",
        f"Download failures: {len(download_failures)}",
        f"Short history (<{MIN_HISTORY} rows): {len(short_history)}",
        f"Qualified setups: {len(results)}",
        f"Alerts: {len(selected)}",
        "",
        "Daily-candle research watchlist, not trade orders."
    ])

    if analyzed < 0.8 * len(symbols):
        send_telegram(summary + "\n\n⚠️ INCOMPLETE SCAN: too little usable market data. No watchlist published; retry required.")
        raise RuntimeError("Insufficient usable market data")
    send_telegram(summary)

    if not selected:
        send_telegram(
            "No qualified setups found today."
        )

    for index, r in enumerate(selected, 1):
        label = (
            "🟢 BULLISH WATCH"
            if r["direction"] == "BULLISH"
            else "🔴 BEARISH WARNING"
        )

        lines = [
            f"📌 STOCK {index}/{len(selected)} — {r['symbol']}",
            label,
            "",
            f"⭐ Score: {r['score']}",
            f"📅 Candle: {r['date']}",
            f"💰 Reference close: Rs {r['price']:.2f}",
            f"📈 RSI: {r['rsi']:.1f}",
            f"📊 Volume: {r['volume']:.2f}x",
            f"🔎 Reasons: {', '.join(r['reasons'])}",
            "",
            f"🛑 Illustrative SL: Rs {r['stop']:.2f}",
            f"🎯 Illustrative target: Rs {r['target']:.2f}",
            f"📦 Max shares (Rs {CAPITAL} capital): {r['quantity']}",
            "",
            "Check live price before any decision."
        ]

        send_telegram("\n".join(lines))
        time.sleep(0.5)

    print(
        f"Analyzed: {analyzed}; "
        f"Signals: {len(results)}; "
        f"Download failures: {len(download_failures)}; "
        f"Short history: {len(short_history)}",
        flush=True
    )


if __name__ == "__main__":
    main()
    print("TELEGRAM_DELIVERY_COMPLETE", flush=True)
