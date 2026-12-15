"""EcoVision AI: collect Indian hard-negative CANDIDATES, not verified labels.
Run from C:\\Model1 with your existing waste environment active.
Uses Python standard library and Pillow (already used by app.py).
"""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent / 'Hard_Negatives_India'
SOURCES = {
    'UrbanScene': ('5gt4fg4rvp', 1, 200, 'Pune, India', 'Patil et al. (2024)'),
    'DATS_2022': ('nfc34n8svj', 2, 75, 'Indian roads', 'Bhakti Paranjape (2022)'),
    'IndiaScene365': ('pwffhg6nhz', 2, 75, 'Indian rural and urban traffic', 'Mane, Arora & Shelke (2026)'),
}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
FIELDS = ['image', 'dataset', 'source_record', 'doi', 'attribution', 'license', 'location', 'original_file', 'sha256', 'review_status']
RNG = random.Random(42)


def request(url, timeout=90):
    if urllib.parse.urlsplit(url).scheme != 'https':
        raise ValueError('Only HTTPS URLs are accepted.')
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'EcoVision-research-dataset-downloader/1.0', 'Accept': '*/*'}), timeout=timeout)


def get_json(url):
    with request(url) as response:
        return json.load(response)


def listing(dataset, version, folder='root', resource='files'):
    url = f'https://data.mendeley.com/public-api/datasets/{dataset}/{resource}?'+urllib.parse.urlencode({'folder_id':folder, 'version':version, '$limit':1000, '$start':0})
    raw = get_json(url)
    if isinstance(raw, list): return raw
    if isinstance(raw, dict):
        for key in (resource, 'items', 'results', 'data'):
            if isinstance(raw.get(key), list): return raw[key]
    raise ValueError('Unexpected file listing response')


def discover(dataset, version):
    queue = ['root']; visited = set(); output = []
    while queue:
        folder = queue.pop(0)
        if folder in visited: continue
        visited.add(folder)
        entries = listing(dataset, version, folder)
        for f in entries:
            details = f.get('content_details') or {}
            url = details.get('download_url') or f.get('download_url')
            if url:
                output.append((f.get('filename') or f.get('name') or 'unknown', url, details.get('size') or f.get('size') or 0))
            elif f.get('id') and (f.get('type') == 'folder' or f.get('is_folder')):
                queue.append(f['id'])
        try:
            for f in listing(dataset, version, folder, 'folders'):
                if f.get('id'): queue.append(f['id'])
        except Exception:
            pass  # Some repository versions expose folders through the file listing instead.
    return list(dict.fromkeys(output))


def download(url, path, size, yes):
    if path.exists() and (not size or path.stat().st_size == size):
        return True
    # Confirm archive transfers that may consume substantial bandwidth.
    if not yes and (not size or size > 500_000_000):
        label = f'{size/1e9:.2f} GB' if size else 'unknown size'
        if input(f'Download {path.name} ({label})? [y/N] ').strip().lower() != 'y':
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    try:
        with request(url, 120) as response, tmp.open('wb') as out:
            total = 0; last = 0
            while True:
                block = response.read(1024*1024)
                if not block: break
                out.write(block); total += len(block)
                if total-last >= 50_000_000:
                    print(f'  downloaded {total/1e6:.0f} MB', flush=True); last = total
        if size and total != size:
            raise IOError(f'File size mismatch: expected {size}, received {total}')
        tmp.replace(path)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def load_manifest():
    path = BASE/'candidate_manifest.csv'
    if not path.exists(): return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_candidate(raw, name, source, rows, hashes):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            if min(im.size) < 200: return False
            im.thumbnail((1600,1600))
            buf = io.BytesIO(); im.save(buf, 'JPEG', quality=92)
        data = buf.getvalue()
    except Exception:
        return False
    sha = hashlib.sha256(data).hexdigest()
    if sha in hashes: return False
    target = BASE/'Candidates'/source/f'{source}_{sha[:20]}.jpg'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    ds, ver, _, location, author = SOURCES[source]
    row = dict(zip(FIELDS, [target.relative_to(BASE).as_posix(), source, f'https://data.mendeley.com/datasets/{ds}/{ver}', f'10.17632/{ds}.{ver}', author, 'CC BY 4.0', location, name, sha, 'UNREVIEWED']))
    manifest = BASE/'candidate_manifest.csv'
    with manifest.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0: writer.writeheader()
        writer.writerow(row)
    rows.append(row); hashes.add(sha)
    return True


def sample_zip(path, source, quota, rows, hashes, prefix='', depth=0):
    if quota <= 0 or depth > 2: return 0
    n = 0
    with zipfile.ZipFile(path) as z:
        imgs = [x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in IMAGE_EXT and 0 < x.file_size < 50_000_000 and '__MACOSX' not in x.filename and not Path(x.filename).name.startswith('._')]
        RNG.shuffle(imgs)
        for member in imgs:
            if n >= quota: break
            n += save_candidate(z.read(member), f'{prefix}{member.filename}', source, rows, hashes)
        if n < quota:
            nested = [x for x in z.infolist() if Path(x.filename).suffix.lower()=='.zip' and not x.is_dir()]
            RNG.shuffle(nested)
            for member in nested:
                if n >= quota: break
                # Use disk, not RAM, for nested archives; never extract arbitrary paths.
                import tempfile
                with tempfile.TemporaryDirectory(dir=BASE/'Archives') as tmp:
                    p = Path(tmp)/'nested.zip'
                    with z.open(member) as src, p.open('wb') as dst: shutil.copyfileobj(src,dst)
                    n += sample_zip(p, source, quota-n, rows, hashes, prefix+member.filename+'/', depth+1)
    return n


def local_candidates(source, quota, rows, hashes):
    folder = BASE/'Archives'/source
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    paths = sorted(folder.rglob('*')); RNG.shuffle(paths)
    for p in paths:
        if n >= quota: break
        if not p.is_file(): continue
        try:
            if p.suffix.lower() in IMAGE_EXT:
                n += save_candidate(p.read_bytes(), str(p.relative_to(folder)), source, rows, hashes)
            elif p.suffix.lower()=='.zip':
                n += sample_zip(p, source, quota-n, rows, hashes, p.name+'/')
        except (OSError, zipfile.BadZipFile, RuntimeError) as e: print(f'  Cannot read {p.name}: {e}')
    return n


def collect(source, target, rows, hashes, yes, local_only):
    ds, version, _, _, _ = SOURCES[source]
    existing = sum(r['dataset']==source and (BASE/r['image']).exists() for r in rows)
    remaining = max(0,target-existing)
    print(f'\n{source}: {existing}/{target} already collected')
    if not remaining: return
    remaining -= local_candidates(source, remaining, rows, hashes)
    if remaining and not local_only:
        try:
            files = discover(ds,version)
            images = [f for f in files if Path(f[0]).suffix.lower() in IMAGE_EXT]
            archives = [f for f in files if Path(f[0]).suffix.lower()=='.zip']
            RNG.shuffle(images); RNG.shuffle(archives)
            for name,url,size in images:
                if remaining <= 0: break
                try:
                    with request(url) as r: raw = r.read(50_000_001)
                    if len(raw) <= 50_000_000:
                        remaining -= save_candidate(raw,name,source,rows,hashes)
                except Exception as e: print(f'  Skipped {name}: {e}')
            for index,(name,url,size) in enumerate(archives):
                if remaining <= 0: break
                try:
                    size = int(size or 0)
                    safe = Path(name.replace('\\','/')).name
                    safe = ''.join(c if c.isalnum() or c in '._-' else '_' for c in safe)
                    path = BASE/'Archives'/source/(hashlib.sha256(name.encode()).hexdigest()[:8]+'_'+safe)
                    # Avoid taking every image from a single archive when several are available.
                    quota = (remaining + len(archives)-index-1)//(len(archives)-index)
                    if download(url,path,size,yes):
                        remaining -= sample_zip(path,source,quota,rows,hashes,name+'/')
                except Exception as e: print(f'  Archive failed: {e}')
            if remaining:
                remaining -= local_candidates(source,remaining,rows,hashes)
        except Exception as e:
            print(f'  Automatic listing/download unavailable: {e}')
    print(f'  Total available: {target-remaining}/{target}')
    if remaining:
        print(f'  Manual fallback: https://data.mendeley.com/datasets/{ds}/{version}')
        print(f'  Use Download All, save ZIP or extracted photos in {BASE / "Archives" / source}')
        print('  Then run the script with --local-only. Extract RAR/7z archives manually first.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['all',*SOURCES], default='all')
    parser.add_argument('--count', type=int, help='Override candidate count per selected dataset')
    parser.add_argument('--yes', action='store_true', help='Allow large archive downloads without asking')
    parser.add_argument('--local-only', action='store_true', help='Sample archives/photos already downloaded manually')
    args = parser.parse_args()
    if args.count is not None and args.count < 1: parser.error('--count must be positive')
    for folder in ('Archives','Candidates','Verified','Test'): (BASE/folder).mkdir(parents=True, exist_ok=True)
    rows=load_manifest(); hashes={r['sha256'] for r in rows if (BASE/r['image']).exists()}
    # Repair manifest if users deleted candidate files.
    kept=[r for r in rows if (BASE/r['image']).exists()]
    if len(kept)!=len(rows):
        rows=kept
        with (BASE/'candidate_manifest.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print('EcoVision: Indian candidate collection. All images require manual waste review.')
    for source,(_,_,target,_,_) in SOURCES.items():
        if args.source in ('all',source): collect(source,args.count or target,rows,hashes,args.yes,args.local_only)
    print(f'\nCandidate images recorded: {len(rows)}. Location: {BASE / "Candidates"}')
    print('Do NOT use as empty-label negatives until checked. Near-duplicate video frames need filtering before splitting.')


if __name__=='__main__':
    main()
