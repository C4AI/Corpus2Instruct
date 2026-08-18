import os
import time
import requests
from datetime import datetime, timezone

OPENAI_ADMIN_KEY = os.getenv("OPENAI_API_KEY")

# Data da primeira compra de créditos.
# Ajuste para a data real.
start_date = datetime(2026, 7, 24, tzinfo=timezone.utc)
start_time = int(start_date.timestamp())

# Total comprado manualmente em créditos.
# Exemplo: 10 + 5 + valor novo.
total_purchased_usd = 15.00

url = "https://api.openai.com/v1/organization/costs"
headers = {
    "Authorization": f"Bearer {OPENAI_ADMIN_KEY}",
    "Content-Type": "application/json",
}

total_spent_usd = 0.0
page = None

while True:
    params = {
        "start_time": start_time,
        "end_time": int(time.time()),
        "limit": 180,
        "bucket_width": "1d",
    }

    if page:
        params["page"] = page

    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()
    data = response.json()

    for bucket in data.get("data", []):
        for result in bucket.get("results", []):
            amount = result.get("amount", {})
            if amount.get("currency") == "usd":
                total_spent_usd += amount.get("value", 0.0)

    if not data.get("has_more"):
        break

    page = data.get("next_page")

remaining_usd = total_purchased_usd - total_spent_usd

print(f"Total comprado: US$ {total_purchased_usd:.2f}")
print(f"Total gasto: US$ {total_spent_usd:.2f}")
print(f"Saldo estimado: US$ {remaining_usd:.2f}")