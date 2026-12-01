"""Download the attributed, checksum-verified original UCI data (CC BY 4.0)."""
import hashlib
from pathlib import Path
import urllib.request

URL='https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'
EXPECTED='56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602'
DEST=Path(__file__).resolve().parents[1]/'data'/'uci_credit_default.zip'

def main():
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if DEST.exists() and hashlib.sha256(DEST.read_bytes()).hexdigest()==EXPECTED:
        print('Verified existing UCI dataset.'); return
    with urllib.request.urlopen(URL,timeout=120) as response:
        payload=response.read()
    if hashlib.sha256(payload).hexdigest()!=EXPECTED:
        raise RuntimeError('Checksum mismatch. Refusing to use a changed dataset.')
    temporary=DEST.with_suffix('.tmp'); temporary.write_bytes(payload); temporary.replace(DEST)
    print(f'Saved {DEST.name}; SHA256 verified.')

if __name__=='__main__': main()
