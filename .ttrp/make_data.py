import csv
import hashlib
import shutil
from pathlib import Path
import json
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone

MONTHS = [f'2025-{m:02d}' for m in range(1, 13)]
IST = timezone(timedelta(hours=5, minutes=30))
FIRST = ['Aarav', 'Diya', 'Kabir', 'Meera', 'Rohan', 'Sana', 'Ishaan', 'Anaya', 'Vihaan', 'Tara', 'Arjun', 'Nila',
         'Dev', 'Kavya', 'Rehan', 'Pari', 'Yash', 'Zoya', 'Neel', 'Ira']
LAST = ['Traders', 'Stores', 'Mart', 'Supplies', 'Wholesale', 'Agencies', 'Enterprises', 'Depot']
CITIES = ['Bhubaneswar', 'Cuttack', 'Pune', 'Indore', 'Nagpur', 'Kochi', 'Jaipur', 'Lucknow', 'Surat', 'Vizag']


def data_sha(folder: str) -> str:
    root = Path(folder)
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob('*') if p.is_file()), key=lambda p: p.relative_to(root).as_posix()):
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f'{path.relative_to(root).as_posix()}\n{file_hash}\n'.encode('utf-8'))
    return digest.hexdigest()


def generate(seed: int, out: str) -> str:
    rnd = random.Random(seed)
    n_customers = rnd.randint(220, 260)
    late_from = n_customers // 2
    p_low, p_high = rnd.uniform(0.12, 0.18), rnd.uniform(0.80, 0.88)
    cancel = rnd.uniform(0.06, 0.10)
    ret = rnd.uniform(0.04, 0.08)
    dup = rnd.uniform(0.005, 0.015)
    cities = rnd.sample(CITIES, 10)

    if Path(out).exists():
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'export'), exist_ok=True)
    products = [(f'P{i:03d}', rnd.choice([45, 60, 85, 120, 150, 240, 320, 480, 650, 900, 1250, 1800])) for i in range(1, 61)]
    customers = []
    for i in range(1, n_customers + 1):
        joined = rnd.choice(MONTHS[:9]) if i > late_from else MONTHS[0]   # half are there from January, half join later
        customers.append({'Customer_ID': f'C{i:04d}', 'name': f'{rnd.choice(FIRST)} {rnd.choice(LAST)}',
                          'city': rnd.choice(cities), 'joined': joined, 'p': rnd.uniform(p_low, p_high),
                          'fav': rnd.sample(products, 6)})
    orders, items, n = [], [], 0
    for c in customers:
        active = False
        for m in MONTHS:
            if m < c['joined']:
                continue
            # A customer who ordered last month is a bit more likely to order again.
            k = sum(rnd.random() < c['p'] * (1.15 if active else 0.85) for _ in range(2))
            active = k > 0
            y, mo = map(int, m.split('-'))
            last_day = (date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1)).day
            for _ in range(k):
                n += 1
                d = date(y, mo, rnd.randint(1, last_day))
                r = rnd.random()
                status = 'FULFILLED' if r < 1-cancel-ret else 'CANCELLED' if r < 1-ret else 'RETURNED'
                oid = f'O{n:05d}'
                orders.append({'Order_ID': oid, 'Customer_ID': c['Customer_ID'], 'Order_Date': d.isoformat(), 'Status': status})
                for pid, price in rnd.sample(c['fav'] + rnd.sample(products, 3), rnd.randint(1, 4)):
                    items.append({'Order_ID': oid, 'Product_ID': pid, 'Quantity': rnd.randint(1, 20), 'Unit_Price_INR': price})
    orders.sort(key=lambda o: (o['Order_Date'], o['Order_ID']))
    # One order placed late on 31 March in UTC, which is 1 April in Indian time (entry B, AC2).
    boundary = next((o for o in orders if o['Order_Date'] == '2025-04-01'), None)
    if boundary is None:
        boundary = next(o for o in orders if o['Order_Date'].startswith('2025-04'))
        boundary['Order_Date'] = '2025-04-01'
        orders.sort(key=lambda o: (o['Order_Date'], o['Order_ID']))

    def write(name, rows, cols):
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in cols})

    write('customers.csv', customers, ['Customer_ID', 'name', 'city'])
    write('orders.csv', orders, ['Order_ID', 'Customer_ID', 'Order_Date', 'Status'])
    write('order_items.csv', items, ['Order_ID', 'Product_ID', 'Quantity', 'Unit_Price_INR'])
    cov = {'complete_months': MONTHS, 'note': 'Months for which every order is in the data.'}
    for p in ('coverage.json', 'export/coverage.json'):
        with open(os.path.join(out, p), 'w', encoding='utf-8') as f:
            json.dump(cov, f, indent=2)
            f.write('\n')

    lines_by = {}
    for it in items:
        lines_by.setdefault(it['Order_ID'], []).append({'product_id': it['Product_ID'], 'qty': it['Quantity'], 'unit_price_inr': it['Unit_Price_INR']})
    events, e = [], 0
    repeated = False
    last_placed = None
    for o in orders:
        d = date.fromisoformat(o['Order_Date'])
        if o is boundary:
            placed = datetime(2025, 3, 31, 20, 0, tzinfo=timezone.utc)
        else:
            placed = datetime(d.year, d.month, d.day, rnd.randint(9, 20), rnd.randint(0, 59), tzinfo=IST).astimezone(timezone.utc)
        steps = [('PLACED', placed)]
        later = placed + timedelta(hours=rnd.randint(6, 60))
        if o['Status'] == 'CANCELLED':
            steps.append(('CANCELLED', later))
        else:
            steps.append(('FULFILLED', later))
            if o['Status'] == 'RETURNED':
                steps.append(('RETURNED', later + timedelta(days=rnd.randint(2, 9))))
        for st, ts in steps:
            e += 1
            ev = {'event_id': f'E{e:06d}', 'order_id': o['Order_ID'], 'customer_id': o['Customer_ID'],
                  'ts': ts.strftime('%Y-%m-%dT%H:%M:%SZ'), 'status': st}
            if st == 'PLACED':
                ev['lines'] = lines_by[o['Order_ID']]
                last_placed = ev
            events.append(ev)
            if rnd.random() < dup:
                events.append(dict(ev))   # the export sometimes repeats a line
                repeated = True
    if not repeated:
        events.append(dict(last_placed))
    events.sort(key=lambda x: (x['ts'], x['event_id']))
    with open(os.path.join(out, 'export', 'order_events.jsonl'), 'w', encoding='utf-8') as f:
        for ev in events:
            f.write(json.dumps(ev, separators=(',', ':')) + '\n')
    return data_sha(out)


if __name__ == '__main__':
    config = Path('ttrp.json')
    if not config.exists():
        print('ttrp.json is missing. Copy ttrp.example.json to ttrp.json and put in the data seed shown on your TTRP board.')
        sys.exit(2)
    try:
        seed = json.loads(config.read_text(encoding='utf-8'))['data_seed']
    except (ValueError, KeyError, TypeError):
        seed = None
    if type(seed) is not int or not 1 <= seed <= 2147483647:
        print('ttrp.json must have "data_seed": a whole number from your TTRP board.')
        sys.exit(2)
    print(f'TTRP-DATA seed={seed} sha={generate(seed, "data/raw")}')
