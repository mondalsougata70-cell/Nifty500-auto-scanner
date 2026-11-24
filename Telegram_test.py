import os
import urllib.request
import urllib.parse

token = os.environ["TELEGRAM_BOT_TOKEN"]
chat_id = os.environ["TELEGRAM_CHAT_ID"]

message = "Nifty 500 Auto Scanner: Telegram connection successful!"

url = f"https://api.telegram.org/bot{token}/sendMessage"

data = urllib.parse.urlencode({
    "chat_id": chat_id,
    "text": message
}).encode()

with urllib.request.urlopen(url, data=data, timeout=30) as response:
    print("Telegram connection successful!")
