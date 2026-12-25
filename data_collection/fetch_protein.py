import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / 'data' / 'protein'

SOURCES = {
    'allComplexes.txt':
        'https://raw.githubusercontent.com/PennHui2016/ProInfer/main/allComplexes.txt',
    'go-basic.obo':
        'http://purl.obolibrary.org/obo/go/go-basic.obo',
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in SOURCES.items():
        dest = OUT_DIR / fname
        print(f'fetching {fname} <- {url}', flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f'  wrote {dest} ({dest.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    main()
