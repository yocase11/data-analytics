"""Generate synthetic agricultural market data.

Produces two CSVs in the output directory:
- synthetic_prices.csv
- synthetic_production.csv
"""
from datetime import datetime, timedelta
import argparse
import os
import numpy as np
import pandas as pd


def generate_prices(start_date, days, districts, crops, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        date = start_date + timedelta(days=d)
        for district in districts:
            # district-level base price multiplier
            district_factor = 1 + 0.05 * (hash(district) % 10 - 5) / 5.0
            for crop in crops:
                # seasonal pattern
                day_of_year = date.timetuple().tm_yday
                seasonal = 1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365 + (hash(crop) % 10))
                base_price = {"Tomato": 30, "Onion": 20, "Banana": 15}.get(crop, 10)
                price = base_price * district_factor * seasonal
                # add noise and trend
                noise = rng.normal(0, base_price * 0.1)
                trend = 0.0005 * d * base_price
                price = max(1.0, price + noise + trend)
                quantity = max(0, int(rng.normal(1000, 300) * seasonal))
                rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "district": district,
                    "crop": crop,
                    "price": round(price, 2),
                    "quantity": quantity,
                })
    return pd.DataFrame(rows)


def generate_production(districts, crops, years=1, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for district in districts:
        for crop in crops:
            area = max(1.0, rng.normal(500, 150))  # hectares
            yield_per_ha = max(0.5, rng.normal(10, 3))
            total_production = area * yield_per_ha
            rows.append({
                "district": district,
                "crop": crop,
                "area_ha": round(area, 2),
                "yield_per_ha": round(yield_per_ha, 2),
                "annual_production": round(total_production, 2),
            })
    return pd.DataFrame(rows)


def main(out_dir, days=365):
    os.makedirs(out_dir, exist_ok=True)
    start_date = datetime.today() - timedelta(days=days)
    # realistic Tamil Nadu districts list for better UI realism
    districts = [
        'Ariyalur','Chengalpattu','Chennai','Coimbatore','Cuddalore','Dharmapuri','Dindigul','Erode',
        'Kallakurichi','Kancheepuram','Kanniyakumari','Karur','Krishnagiri','Madurai','Mayiladuthurai',
        'Nagapattinam','Namakkal','Nilgiris','Perambalur','Pudukkottai','Ramanathapuram','Ranipet',
        'Salem','Sivaganga','Tenkasi','Thanjavur','Theni','Thoothukudi','Tiruchirappalli','Tirunelveli',
        'Tirupattur','Tiruppur','Tiruvallur','Tiruvannamalai','Tiruvarur','Vellore','Villupuram','Virudhunagar'
    ]
    crops = ["Tomato", "Onion", "Banana"]

    prices = generate_prices(start_date, days, districts, crops)
    prod = generate_production(districts, crops)

    prices_path = os.path.join(out_dir, "synthetic_prices.csv")
    prod_path = os.path.join(out_dir, "synthetic_production.csv")
    prices.to_csv(prices_path, index=False)
    prod.to_csv(prod_path, index=False)
    print(f"Wrote: {prices_path} ({len(prices)} rows)")
    print(f"Wrote: {prod_path} ({len(prod)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--days", type=int, default=365)
    args = parser.parse_args()
    main(args.out_dir, days=args.days)
