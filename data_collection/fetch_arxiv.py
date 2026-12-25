import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / 'data' / 'arxiv'

API = 'https://export.arxiv.org/api/query'
ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV = '{http://arxiv.org/schemas/atom}'

DEFAULT_CATEGORIES = ['cs.LG', 'cs.CV', 'cs.CL', 'cs.RO', 'cs.CR', 'cs.SE']

CHUNK = 200
DELAY = 3.0
MAX_RETRIES = 4


def _fetch_page(category, start, chunk):
    q = urllib.parse.urlencode({
        'search_query': f'cat:{category}',
        'sortBy': 'submittedDate',
        'sortOrder': 'descending',
        'start': start,
        'max_results': chunk,
    })
    url = f'{API}?{q}'
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(DELAY * (attempt + 1))
    raise RuntimeError(f'failed page cat={category} start={start}: {last_err}')


def _parse(xml_bytes):
    """Extract {id, primary_category, authors} records from an arXiv Atom response, dropping incomplete entries."""
    root = ET.fromstring(xml_bytes)
    out = []
    for entry in root.findall(f'{ATOM}entry'):
        idu = entry.findtext(f'{ATOM}id') or ''
        arxiv_id = idu.rsplit('/', 1)[-1].split('v')[0] if idu else ''
        prim = entry.find(f'{ARXIV}primary_category')
        primary = prim.get('term') if prim is not None else None
        authors = [a.findtext(f'{ATOM}name', '').strip()
                   for a in entry.findall(f'{ATOM}author')]
        authors = [a for a in authors if a]
        if arxiv_id and primary and authors:
            out.append({'id': arxiv_id, 'primary_category': primary,
                        'authors': authors})
    return out


def fetch_category(category, per_cat):
    records, start = [], 0
    while len(records) < per_cat:
        chunk = min(CHUNK, per_cat - len(records))
        page = _parse(_fetch_page(category, start, chunk))
        if not page:
            break
        records.extend(page)
        print(f'  {category}: {len(records)}/{per_cat}', flush=True)
        start += chunk
        time.sleep(DELAY)
    return records[:per_cat]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-cat', type=int, default=2000)
    ap.add_argument('--categories', nargs='+', default=DEFAULT_CATEGORIES)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / 'papers.jsonl'

    seen = {}
    for cat in args.categories:
        print(f'fetching {cat} ...', flush=True)
        for rec in fetch_category(cat, args.per_cat):
            seen[rec['id']] = rec

    with open(out_path, 'w', encoding='utf-8') as f:
        for rec in seen.values():
            f.write(json.dumps(rec) + '\n')

    print(f'\nwrote {len(seen)} unique papers -> {out_path}')
    from collections import Counter
    cc = Counter(r['primary_category'] for r in seen.values())
    print('primary_category distribution (top 12):')
    for c, n in cc.most_common(12):
        print(f'  {c:>10s}: {n}')


if __name__ == '__main__':
    main()
