# Cell 68 - Sample Images and Persistent-Error Gallery (export only)
# Exports the small set of real images needed for two paper figures:
#   (a) Fig. 2: representative images per cohort and lesion type
#       (Center A, Center B / BUS-BRA, BUS-UCLM)
#   (b) Error gallery: pooled-internal-test images misclassified by every
#       E10 seed at the frozen threshold (the 31 cases of Cell 60)
# Images are drawn by a fixed rule (random_state 0), not chosen by eye.
# Nothing is trained, evaluated or written to Drive: images are read directly
# from the dataset zips and saved, resized, to /content/cell68_outputs.zip.
#
# Setup: Cell R only (DRIVE_ROOT, DRIVE_MANIFESTS, DRIVE_RESULTS).

import io, json, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

ZIP_DIR = DRIVE_ROOT / 'data'
ZIPS = {'dev': ZIP_DIR / 'BUS_UC_AND_BUSI.zip',
        'bra': ZIP_DIR / 'BUSBRA_External.zip',
        'uclm': ZIP_DIR / 'BUS_UCLM.zip'}
OUT = Path('/content/cell68_outputs')
shutil.rmtree(OUT, ignore_errors=True)
(OUT / 'samples').mkdir(parents=True)
(OUT / 'errors').mkdir(parents=True)
THR_E10, SEEDS, MAXSIDE = 0.6873, [42, 43, 44], 320

handles = {k: zipfile.ZipFile(v) for k, v in ZIPS.items()}
members = {k: [m for m in z.namelist() if not m.endswith('/')]
           for k, z in handles.items()}


def find_member(key, path):
    """Zip member whose last three path parts match the manifest path."""
    tail = '/'.join(Path(path).parts[-3:]).lower()
    hits = [m for m in members[key] if m.lower().endswith(tail)]
    if not hits:                       # fall back to the file name alone
        name = Path(path).name.lower()
        hits = [m for m in members[key] if m.lower().endswith('/' + name)]
    assert len(hits) == 1, f"{key}: {len(hits)} matches for {path}"
    return hits[0]


def read(key, path, mode):
    a = Image.open(io.BytesIO(handles[key].read(find_member(key, path))))
    if mode == 'mask':
        a = np.array(a)
        if a.ndim == 3:                # BUS-UCLM masks are colour coded
            a = a[..., :3].max(axis=2)
        return Image.fromarray(((a > 0) * 255).astype(np.uint8))
    return a.convert('L')


def save_pair(key, row, folder, stem):
    img = read(key, row['image_path'], 'img')
    msk = read(key, row['mask_path'], 'mask').resize(img.size, Image.NEAREST)
    s = MAXSIDE / max(img.size)
    if s < 1:
        size = (round(img.size[0] * s), round(img.size[1] * s))
        img, msk = img.resize(size, Image.BILINEAR), msk.resize(size, Image.NEAREST)
    img.save(OUT / folder / f'{stem}_img.png')
    msk.save(OUT / folder / f'{stem}_mask.png')


# --- (a) Representative samples -------------------------------------------

SOLID = ['fibroadenoma']
CYSTIC = ['cyst', 'cystic', 'abscess', 'galactocele', 'seroma', 'hematoma']
rows = []

dev = pd.read_csv(DRIVE_MANIFESTS / 'test.csv')
for lab, n, tag in [(0, 2, 'benign'), (1, 1, 'malignant')]:
    for i, r in enumerate(dev[dev.label == lab].sample(n, random_state=0).to_dict('records')):
        stem = f'A_{tag}{i}'
        save_pair('dev', r, 'samples', stem)
        rows.append({'stem': stem, 'cohort': 'Center A', 'sample_id': r['sample_id'],
                     'label': lab, 'type': tag})

bra = pd.read_csv(DRIVE_MANIFESTS / 'external_manifest.csv')
h = bra.histology.astype(str).str.lower()
groups = {'cystic': (bra.label == 0) & h.apply(lambda x: any(c in x for c in CYSTIC)),
          'fibroadenoma': (bra.label == 0) & (h == 'fibroadenoma'),
          'malignant': bra.label == 1}
for tag, m in groups.items():
    r = bra[m].sample(1, random_state=0).iloc[0].to_dict()
    stem = f'B_{tag}'
    save_pair('bra', r, 'samples', stem)
    rows.append({'stem': stem, 'cohort': 'Center B (BUS-BRA)', 'sample_id': r['sample_id'],
                 'label': int(r['label']), 'type': tag, 'histology': r['histology'],
                 'birads': r['birads']})

uclm = pd.read_csv(DRIVE_MANIFESTS / 'uclm_manifest.csv')
for lab, n, tag in [(0, 2, 'benign'), (1, 1, 'malignant')]:
    for i, r in enumerate(uclm[uclm.label == lab].sample(n, random_state=0).to_dict('records')):
        stem = f'U_{tag}{i}'
        save_pair('uclm', r, 'samples', stem)
        rows.append({'stem': stem, 'cohort': 'BUS-UCLM', 'sample_id': r['sample_id'],
                     'label': lab, 'type': tag})

pd.DataFrame(rows).to_csv(OUT / 'samples' / 'samples.csv', index=False)
print(f"Samples exported: {len(rows)}")


# --- (b) Persistent errors of the two-center model ------------------------

ft = [pd.read_csv(DRIVE_RESULTS / 'runs' / f'E10_merged_seed{s}' / 'predictions_test.csv')
      .set_index('sample_id').sort_index() for s in SEEDS]
y = ft[0].y_true
wrong = np.all([((f.y_prob >= THR_E10).astype(int) != y).values for f in ft], axis=0)
ens = pd.concat([f.y_prob for f in ft], axis=1).mean(axis=1)
err_ids = y.index[wrong]
print(f"Images wrong in every seed: {len(err_ids)}  (Cell 60 reported 31)")

merged = pd.read_csv(DRIVE_MANIFESTS / 'merged' / 'merged_manifest.csv').set_index('sample_id')
bra_meta = bra.set_index('sample_id')
err = merged.loc[err_ids].copy()
err['p_ensemble'] = ens.loc[err_ids].values
err['y_true'] = y.loc[err_ids].values

# Six from BUS-BRA (histology and BI-RADS available) and two from Center A
pick = pd.concat([err[err.cohort == 'bus_bra'].sample(6, random_state=0),
                  err[err.cohort == 'development'].sample(2, random_state=0)])
erows = []
for i, (sid, r) in enumerate(pick.iterrows()):
    key = 'bra' if r.cohort == 'bus_bra' else 'dev'
    stem = f'E{i}'
    save_pair(key, r.to_dict(), 'errors', stem)
    meta = bra_meta.loc[r.orig_id] if key == 'bra' else None
    erows.append({'stem': stem, 'sample_id': sid, 'cohort': r.cohort,
                  'label': int(r.y_true), 'p_ensemble': round(float(r.p_ensemble), 4),
                  'histology': meta['histology'] if meta is not None else 'n/a',
                  'birads': meta['birads'] if meta is not None else 'n/a'})
pd.DataFrame(erows).to_csv(OUT / 'errors' / 'errors.csv', index=False)
err[['cohort', 'y_true', 'p_ensemble']].to_csv(OUT / 'errors' / 'all_persistent_errors.csv')
print(pd.DataFrame(erows).to_string(index=False))

zip_path = shutil.make_archive('/content/cell68_outputs', 'zip', OUT)
print(f"\nZipped: {zip_path}")
try:
    from google.colab import files
    files.download(zip_path)
except Exception as e:
    print(f"Download from the Colab file browser. ({e})")
