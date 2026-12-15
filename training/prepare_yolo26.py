"""Build a provisional YOLO26 dataset from EcoVision's previous ZIPs.
Retains old Stage 4 train/validation boundary; batch 4 validation is a
provisional comparison test, NOT an independent unseen positive test.
"""
from pathlib import Path, PurePosixPath
import argparse, hashlib, re, zipfile, json, shutil
from collections import Counter

EXTS={'.jpg','.jpeg','.png','.webp','.bmp'}

def prepare(base):
    base=Path(base); source=base/'archives'; out=base/'dataset'; temp=base/'dataset_building'
    if out.exists() or temp.exists():
        raise RuntimeError('dataset or dataset_building already exists. Inspect it before rebuilding; nothing was overwritten.')
    def locate(*names):
        found=[source/n for n in names if (source/n).is_file()]
        if len(found)!=1: raise ValueError(f'Expected exactly one archive from {names}; found {found}')
        return found[0]
    batches=[locate('waste_bacth1.zip','waste_batch1.zip','waste_ds_b1.zip')]
    batches += [locate(f'waste_batch{i}.zip',f'waste_ds_b{i}.zip') for i in (2,3,4)]
    old=locate('no_waste_resized.zip','waste_ds_neg.zip')
    new=locate('indian_negatives.zip')
    seen={}; counts=Counter(); skipped=[]
    for split in ('train','val','test'):
        for kind in ('images','labels'): (temp/kind/split).mkdir(parents=True,exist_ok=True)
    def add(z, member, split, key, label):
        p=PurePosixPath(member); data=z.read(member); digest=hashlib.sha256(data).hexdigest()
        if digest in seen:
            prev=seen[digest]
            raise ValueError(f'Duplicate image: {member} ({split}) matches {prev}. Resolve before training.')
        seen[digest]=(member,split)
        dest=temp/'images'/split/(key+p.suffix.lower()); dest.write_bytes(data)
        (temp/'labels'/split/(key+'.txt')).write_text(label,encoding='utf-8')
        counts[(split,'waste' if label.strip() else 'clean')]+=1
    def members(z):
        return sorted(n for n in z.namelist() if not n.endswith('/') and PurePosixPath(n).suffix.lower() in EXTS and '__MACOSX' not in n)
    try:
        for batch, archive in enumerate(batches,1):
            with zipfile.ZipFile(archive) as z:
                imgs=[n for n in members(z) if PurePosixPath(n).parent.name=='images']
                if len(imgs)!=250: print(f'WARNING: batch {batch}: expected 250 images, found {len(imgs)}')
                if not imgs: raise ValueError(f'No annotated images found in {archive}; need images/ and labels/, not raw photos.')
                for n in imgs:
                    p=PurePosixPath(n); m=re.fullmatch(r'w(\d+)',p.stem)
                    if not m: raise ValueError(f'Unexpected positive name: {n}')
                    label_path=str(p.parent.parent/'labels'/p.with_suffix('.txt').name)
                    if label_path not in z.namelist(): raise ValueError(f'Missing label {label_path} in {archive}')
                    label=z.read(label_path).decode('utf-8-sig')
                    if not label.strip():
                        skipped.append(f'{archive.name}: {n} (empty positive annotation; needs review)'); continue
                    num=int(m.group(1)); split='train' if num%5 else ('test' if batch==4 else 'val')
                    add(z,n,split,f'b{batch}_{p.stem}',label)
        with zipfile.ZipFile(old) as z:
            imgs=members(z); annotated=[n for n in imgs if PurePosixPath(n).parent.name=='images' and re.fullmatch(r'n\d+',PurePosixPath(n).stem)]
            if annotated: imgs=annotated
            else: imgs=[n for n in imgs if 'preview' not in PurePosixPath(n).parts]
            if len(imgs)!=300: raise ValueError(f'Expected 300 old negatives; found {len(imgs)}. Check original archive.')
            for i,n in enumerate(imgs):
                # For raw archive match autolabel.py sorted file order; preserve old index split.
                idx=int(PurePosixPath(n).stem[1:]) if annotated else i
                if annotated:
                    p=PurePosixPath(n); lab=str(p.parent.parent/'labels'/p.with_suffix('.txt').name)
                    if lab not in z.namelist() or z.read(lab).strip(): raise ValueError(f'Not a verified empty label: {lab}')
                split='test' if idx>=240 else ('val' if idx%5==0 else 'train')
                add(z,n,split,f'oldneg_{idx:05d}','')
        with zipfile.ZipFile(new) as z:
            for folder,split in [('Verified','train'),('Test','test')]:
                imgs=[n for n in members(z) if folder in PurePosixPath(n).parts[:-1]]
                if not imgs: raise ValueError(f'No photos in {folder} inside indian_negatives.zip')
                for i,n in enumerate(imgs): add(z,n,split,f'indian_{folder.lower()}_{i:05d}','')
        for split in ('train','val','test'):
            if not counts[split,'waste'] or not counts[split,'clean']: raise ValueError(f'{split} needs both waste and clean images')
        report={s:{k:counts[s,k] for k in ('waste','clean')} for s in ('train','val','test')}
        report['excluded_positive_images']=skipped
        (temp/'preparation_report.json').write_text(json.dumps(report,indent=2))
        temp.rename(out)
        print(json.dumps(report,indent=2)); print('Dataset:',out)
        print('WARNING: positive test is reused Stage 4 validation; not independent. Review scene overlap manually before training.')
    except Exception:
        shutil.rmtree(temp,ignore_errors=True); raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--base',required=True); prepare(parser.parse_args().base)
