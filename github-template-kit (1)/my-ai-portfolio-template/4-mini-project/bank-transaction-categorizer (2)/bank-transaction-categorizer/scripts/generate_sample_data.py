"""Generate the SYNTHETIC bank statement used by the app (data/bank_transactions.csv).

All names, merchants-to-amount patterns and account numbers are fictional.
Run:  python scripts/generate_sample_data.py
"""
import csv
import random
from datetime import date
from pathlib import Path

rng = random.Random(42)
OUT = Path(__file__).resolve().parent.parent / "data" / "bank_transactions.csv"
MONTHS = [(2026, 9, "SEP"), (2026, 10, "OCT"), (2026, 11, "NOV")]


def ref(n=12):
    return "".join(rng.choice("0123456789") for _ in range(n))


def amt(lo, hi):
    return round(rng.uniform(lo, hi), 2)


FOOD = [("UPI/ZOMATO/{r}", 180, 1200), ("UPI/SWIGGY/{r}", 150, 950), ("UPI/SWIGGY INSTAMART/{r}", 250, 1400),
        ("POS 4512XXXXXXXX1234 STARBUCKS COFFEE", 220, 640), ("UPI/BIGBASKET/{r}", 600, 2400),
        ("UPI/DOMINOS PIZZA/{r}", 300, 900), ("UPI/BARBEQUE NATION/{r}", 900, 2600),
        ("POS 4512XXXXXXXX1234 KPN FARM FRESH", 200, 700), ("UPI/BLINKIT/{r}", 200, 1100),
        ("UPI/CHAI POINT/{r}", 60, 240)]
SHOP = [("UPI/AMAZON PAY/{r}", 400, 4500), ("POS 4512XXXXXXXX1234 FLIPKART", 500, 5200),
        ("UPI/MYNTRA/{r}", 700, 3500), ("POS 4512XXXXXXXX1234 DECATHLON", 900, 4200),
        ("UPI/AJIO/{r}", 500, 2800), ("POS 4512XXXXXXXX1234 RELIANCE TRENDS", 800, 3000),
        ("UPI/NYKAA/{r}", 350, 2200)]
OTHER = [("UPI/AIRTEL POSTPAID/{r}", 399, 599), ("BESCOM ELECTRICITY BILL PAYMENT", 650, 1900),
         ("UPI/NETFLIX/{r}", 199, 649), ("ATM WDL {r6} BANGALORE", 1000, 5000),
         ("UPI/IRCTC/{r}", 300, 1800), ("UPI/UBER INDIA/{r}", 90, 520), ("UPI/OLA CABS/{r}", 80, 480),
         ("SMS ALERT CHARGES", 17, 24), ("UPI/APOLLO PHARMACY/{r}", 120, 900)]
PEOPLE = ["RAHUL K", "PRIYA S", "SURESH M", "ANITA R", "KARTHIK V", "DIVYA N"]

rows = []  # (date, narration, debit, credit)
for y, m, mon in MONTHS:
    d = lambda day: date(y, m, day)
    rows.append((d(1), f"NEFT-ACME TECHNOLOGIES PVT LTD-SALARY {mon}{y}", None, 85000.00))
    rows.append((d(5), f"RENT {mon}-{y} UPI/MR SHARMA OWNER/{ref()}" if m != 10 else f"UPI/MR SHARMA/{ref()}/RENT FOR {mon}", 18000.00, None))
    rows.append((d(7), "ACH D- HDFC BANK HOME LOAN EMI 5521", 12500.00, None))
    rows.append((d(9), "BAJAJ FINSERV EMI 0001234", 3200.00, None))
    for _ in range(15):
        t, lo, hi = rng.choice(FOOD)
        rows.append((d(rng.randint(2, 28)), t.format(r=ref()), amt(lo, hi), None))
    for _ in range(6):
        t, lo, hi = rng.choice(SHOP)
        rows.append((d(rng.randint(2, 28)), t.format(r=ref()), amt(lo, hi), None))
    for _ in range(7):
        t, lo, hi = rng.choice(OTHER)
        rows.append((d(rng.randint(2, 28)), t.format(r=ref(), r6=ref(5)), amt(lo, hi), None))
    for _ in range(3):
        p = rng.choice(PEOPLE)
        rows.append((d(rng.randint(2, 28)), rng.choice([f"UPI/{p}/{ref()}/PAYMENT FROM PHONE", f"IMPS/P2A/{ref()}/{p}"]), amt(500, 4000), None))
    rows.append((d(rng.randint(10, 25)), f"UPI/{rng.choice(PEOPLE)}/{ref()}/RECEIVED", None, amt(500, 3000)))
    rows.append((d(20), "NEFT-TO SELF SAVINGS A/C 123456789012", 5000.00, None))
    # refund credits (edge case)
    rows.append((d(rng.randint(12, 26)), f"REFUND/AMAZON PAY/ORDER {rng.randint(1000, 9999)}", None, amt(400, 1800)))
    if m != 10:
        rows.append((d(rng.randint(12, 26)), f"UPI/ZOMATO REFUND/{ref()}/ORDER CANCELLED", None, amt(150, 600)))
    # reference-number-only narrations (edge case)
    rows.append((d(rng.randint(3, 27)), f"REF {ref(10)}", amt(200, 2500), None))
    rows.append((d(rng.randint(3, 27)), f"UPI/{ref()}", amt(100, 1500), None))
    if m == 11:
        rows.append((d(27), f"TXN {rng.randint(10000, 99999)}", None, amt(300, 1200)))
    rows.append((d(28), "INT.PD:SB A/C INTEREST CREDIT", None, amt(80, 160)))

rows.sort(key=lambda r: r[0])
balance = 40000.00
OUT.parent.mkdir(exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["txn_date", "narration", "debit", "credit", "balance"])
    for dt, narr, deb, cred in rows:
        balance = round(balance - (deb or 0) + (cred or 0), 2)
        assert balance >= 0, "balance went negative - lower the spending"
        w.writerow([dt.isoformat(), narr, f"{deb:.2f}" if deb else "", f"{cred:.2f}" if cred else "", f"{balance:.2f}"])
print(f"Wrote {len(rows)} rows to {OUT}")
