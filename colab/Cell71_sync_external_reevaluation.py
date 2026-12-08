# Cell 71 - External Re-evaluation of the Synchronized-View Models
# Follows Cell 70. Nothing is trained or tuned.
#
# Question. Does fixing the graph/CNN augmentation mismatch (Cell 70) change
# any external result the paper reports? Every external comparison is redone
# for the synchronized models (E7c_sync, E10_sync) next to the originals
# (E7c, E10_merged), with the same images, thresholds rule and subject-level
# paired bootstrap as Cell 69 (2,000 replicates, rng 42).
#
#   (a) BUS-BRA, all images, zero-shot: E7c vs E7c_sync (AUROC, and the
#       fibroadenoma subgroup at the development-validation threshold)
#   (b) BUS-BRA test partition (280 images): E10 vs E10_sync, and
#       E10_sync - E7c_sync (the merged-training gain)
#   (c) BUS-UCLM (264 images, 36 subjects): all four models; paired
#       contrasts sync - original and E10_sync - E7c_sync
#   (d) threshold-matched comparison on BUS-UCLM (validation sensitivity
#       >= 0.80) for the synchronized pair, as in Cell 69 (c)
#
# Setup: the Cell 70 setup cells (R, 11, 13, 14, 15, 17, 22, 22b, 23, 25, 66b),
# Cell 70 finished and BUS-BRA on local disk (Cell 70 extracts it). BUS-UCLM
# is extracted below from data/BUS_UCLM.zip, as Cell 62 does.
#
# Outputs: /content/cell71_outputs (zipped and downloaded) and
#   results/sync_external_summary.csv on Drive.

import json, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data as GeoData
from torch_geometric.loader import DataLoader as GeoDataLoader

required = ['MSAGraphNet', 'MULTISCALE_DIM', 'apply_transform', 'eval_transform',
            'IMAGENET_MEAN', 'IMAGENET_STD', 'select_threshold', 'DEVICE']
missing = [n for n in required if n not in globals()]
assert not missing, f"Missing: {missing}. Run the setup cells listed above."

SEEDS, N_BOOT, SENS_TARGET = [42, 43, 44], 2000, 0.80
RUNS = DRIVE_RESULTS / 'runs'
CACHE_DIR = DRIVE_ROOT / 'cache' / 'graphs'
OUT = Path('/content/cell71_outputs')
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
rng = np.random.default_rng(42)
for e in ['E7c_sync', 'E10_sync']:
    for s in SEEDS:
        assert (RUNS / f'{e}_seed{s}' / 'best.pt').exists(), f"{e} seed {s}: run Cell 70"


# --- Inference (same preprocessing as Cells 51, 64 and 69) -----------------

def load_mask_bra(path):                  # as in Cell 51
    return np.array(Image.open(path).convert('L'))


def load_mask_uclm(path):                 # as in Cell 69 (masks are RGB)
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    return a


class EvalDataset(torch.utils.data.Dataset):
    def __init__(self, graphs, meta, mask_fn):
        self.graphs, self.meta, self.mask_fn = graphs, meta, mask_fn

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        g = self.graphs[idx]
        row = self.meta.loc[g['sample_id']]
        img = np.array(Image.open(row.image_path).convert('L'))
        msk = self.mask_fn(row.mask_path)
        if msk.shape != img.shape:
            msk = np.array(Image.fromarray(msk).resize(
                (img.shape[1], img.shape[0]), Image.NEAREST))
        img_a, _ = apply_transform(img, msk, eval_transform)
        x = img_a.astype(np.float32) / 255.0
        x = np.stack([x, x, x], axis=-1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        d = GeoData(x=g['x'].float(), edge_index=g['edge_index'].long(),
                    pos=g['pos'], overlap=g['overlap'], y=g['y'],
                    sample_id=g['sample_id'])
        d.image = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
        return d


def build_model(exp_id):
    cfg = json.loads((RUNS / f'{exp_id}_seed42' / 'config.json').read_text())
    hidden = tuple(cfg.get('gat_hidden', (320, 160, 96)))
    return lambda: MSAGraphNet(MULTISCALE_DIM, hidden=hidden,
                               dropout=cfg.get('dropout', 0.5),
                               cnn_dim=cfg.get('cnn_dim', 256)).to(DEVICE)


@torch.no_grad()
def predict(exp_id, graphs, meta, mask_fn):
    """Seed-mean probability per image, indexed by unprefixed sample_id."""
    make = build_model(exp_id)
    loader = GeoDataLoader(EvalDataset(graphs, meta, mask_fn), batch_size=16,
                           shuffle=False, num_workers=0)
    per_seed = []
    for seed in SEEDS:
        model = make()
        model.load_state_dict(torch.load(RUNS / f'{exp_id}_seed{seed}' / 'best.pt'))
        model.eval()
        probs, sids, ys = [], [], []
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, batch.batch, batch.image)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            sids.extend(batch.sample_id)
            ys.append(batch.y.cpu().numpy())
        per_seed.append(pd.Series(np.concatenate(probs), index=sids))
    return pd.DataFrame({'y_true': np.concatenate(ys),
                         'y_prob': pd.concat(per_seed, axis=1).mean(axis=1).values},
                        index=sids).sort_index()


def seed_mean(exp_id, split):
    fr = [pd.read_csv(RUNS / f'{exp_id}_seed{s}' / f'predictions_{split}.csv')
          .set_index('sample_id').sort_index() for s in SEEDS]
    return pd.DataFrame({'y_true': fr[0].y_true,
                         'y_prob': pd.concat([f.y_prob for f in fr], axis=1)
                         .mean(axis=1)})


def val_threshold(exp_id):
    v = seed_mean(exp_id, 'val')
    t = select_threshold(v.y_true.values, v.y_prob.values)
    return float(t[0]) if isinstance(t, tuple) else float(t)


# --- Subject-level paired bootstrap (Cell 69, generalized) -----------------

def paired_boot(df, col_a, col_b, label, n_boot=N_BOOT):
    """AUROC(col_b) - AUROC(col_a), resampling subjects (group_key)."""
    groups = df.group_key.unique()
    idx = {g: np.where(df.group_key.values == g)[0] for g in groups}
    y, pa, pb = df.y_true.values, df[col_a].values, df[col_b].values
    d = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])
        if len(np.unique(y[pick])) < 2:
            continue
        d.append(roc_auc_score(y[pick], pb[pick]) - roc_auc_score(y[pick], pa[pick]))
    d = np.array(d)
    auc_a, auc_b = roc_auc_score(y, pa), roc_auc_score(y, pb)
    return {'comparison': label, 'subjects': len(groups), 'images': len(df),
            'auroc_a': auc_a, 'auroc_b': auc_b, 'delta_auroc': auc_b - auc_a,
            'ci_low': np.percentile(d, 2.5), 'ci_high': np.percentile(d, 97.5),
            'boot_p_two_sided': min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
            'valid_reps': len(d)}


rows = []

# --- (a) BUS-BRA, all images, zero-shot: E7c vs E7c_sync -------------------

ext_meta = pd.read_csv(DRIVE_MANIFESTS / 'external_manifest.csv').set_index('sample_id')
ext_graphs = torch.load(CACHE_DIR / 'external_proposed_v0.pt', weights_only=False)
e7c_bra_saved = pd.read_csv(DRIVE_RESULTS / 'external_predictions_E7c.csv'
                            ).set_index('sample_id').sort_index()
e7c_bra = predict('E7c', ext_graphs, ext_meta, load_mask_bra)
e7s_bra = predict('E7c_sync', ext_graphs, ext_meta, load_mask_bra)
assert np.abs(e7c_bra.y_prob - e7c_bra_saved.loc[e7c_bra.index, 'y_prob']).max() < 1e-4, \
    "Recomputed E7c BUS-BRA probabilities differ from Cell 51"

bra_all = pd.DataFrame({'y_true': e7c_bra.y_true, 'p_E7c': e7c_bra.y_prob,
                        'p_E7c_sync': e7s_bra.y_prob}).join(
    ext_meta[['patient_id', 'histology']])
bra_all['group_key'] = bra_all.patient_id
rows.append(paired_boot(bra_all, 'p_E7c', 'p_E7c_sync',
                        'BUS-BRA all, zero-shot: E7c_sync - E7c'))

thr = {e: val_threshold(e) for e in ['E7c', 'E7c_sync', 'E10_merged', 'E10_sync']}
fa = bra_all[bra_all.histology.astype(str).str.lower() == 'fibroadenoma']
fa_rows = []
for e, col in [('E7c', 'p_E7c'), ('E7c_sync', 'p_E7c_sync')]:
    fa_rows.append({'model': e, 'threshold': thr[e], 'fibroadenoma_n': len(fa),
                    'fibroadenoma_mean_prob': fa[col].mean(),
                    'fibroadenoma_accuracy': (fa[col] < thr[e]).mean(),
                    'bra_all_auroc': roc_auc_score(bra_all.y_true, bra_all[col])})
fa_tab = pd.DataFrame(fa_rows)

# --- (b) BUS-BRA test partition (280): E10 vs E10_sync ---------------------

merged = pd.read_csv(DRIVE_MANIFESTS / 'merged' / 'merged_manifest.csv').set_index('sample_id')
e10_t, e10s_t = seed_mean('E10_merged', 'test'), seed_mean('E10_sync', 'test')
assert (e10_t.index == e10s_t.index).all()
bra_t = pd.DataFrame({'y_true': e10_t.y_true, 'p_E10': e10_t.y_prob,
                      'p_E10_sync': e10s_t.y_prob}).join(
    merged[['group_key', 'cohort', 'orig_id']])
bra_t = bra_t[bra_t.cohort == 'bus_bra'].copy()
assert len(bra_t) == 280
bra_t['p_E7c_sync'] = e7s_bra.loc[bra_t.orig_id, 'y_prob'].values
rows.append(paired_boot(bra_t, 'p_E10', 'p_E10_sync',
                        'BUS-BRA test: E10_sync - E10'))
rows.append(paired_boot(bra_t, 'p_E7c_sync', 'p_E10_sync',
                        'BUS-BRA test: E10_sync - E7c_sync'))

# --- (c) BUS-UCLM: all four models ------------------------------------------

UCLM_LOCAL = Path('/content/workspace/data/uclm')          # as in Cell 62
if not UCLM_LOCAL.exists() or not any(UCLM_LOCAL.rglob('*')):
    import zipfile
    UCLM_LOCAL.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DRIVE_ROOT / 'data' / 'BUS_UCLM.zip') as zf:
        zf.extractall(UCLM_LOCAL)
uclm_meta = pd.read_csv(DRIVE_MANIFESTS / 'uclm_manifest.csv').set_index('sample_id')
assert Path(uclm_meta.image_path.iloc[0]).exists(), "BUS-UCLM images not on local disk"
uclm_graphs = torch.load(CACHE_DIR / 'uclm_proposed_v0.pt', weights_only=False)
u = {e: predict(e, uclm_graphs, uclm_meta, load_mask_uclm)
     for e in ['E7c', 'E7c_sync', 'E10_merged', 'E10_sync']}
uclm = pd.DataFrame({'y_true': u['E7c'].y_true,
                     **{f'p_{e}': u[e].y_prob for e in u}}).join(uclm_meta[['group_key']])
for e, want in [('E7c', 0.7907), ('E10_merged', 0.8747)]:
    got = roc_auc_score(uclm.y_true, uclm[f'p_{e}'])
    assert abs(got - want) < 5e-4, (e, got, want)
rows.append(paired_boot(uclm, 'p_E7c', 'p_E7c_sync', 'BUS-UCLM: E7c_sync - E7c'))
rows.append(paired_boot(uclm, 'p_E10_merged', 'p_E10_sync', 'BUS-UCLM: E10_sync - E10'))
rows.append(paired_boot(uclm, 'p_E7c_sync', 'p_E10_sync',
                        'BUS-UCLM: E10_sync - E7c_sync'))
boot = pd.DataFrame(rows)

# --- (d) Threshold-matched, synchronized pair, BUS-UCLM ---------------------

def thr_for_sens(y, p, target=SENS_TARGET):
    best = None
    for t in np.unique(p):
        pred = p >= t
        sens, spec = pred[y == 1].mean(), (~pred[y == 0]).mean()
        if sens >= target and (best is None or spec > best[1]):
            best = (t, spec)
    return float(best[0])


def sens_spec(y, p, t):
    pred = p >= t
    return pred[y == 1].mean(), (~pred[y == 0]).mean()


tm_rows = []
y = uclm.y_true.values
groups = uclm.group_key.unique()
gidx = {g: np.where(uclm.group_key.values == g)[0] for g in groups}
for a, b in [('E7c', 'E10_merged'), ('E7c_sync', 'E10_sync')]:
    ta = thr_for_sens(*seed_mean(a, 'val')[['y_true', 'y_prob']].values.T)
    tb = thr_for_sens(*seed_mean(b, 'val')[['y_true', 'y_prob']].values.T)
    sa, sb = sens_spec(y, uclm[f'p_{a}'].values, ta), sens_spec(y, uclm[f'p_{b}'].values, tb)
    dse, dsp = [], []
    for _ in range(N_BOOT):
        pick = np.concatenate([gidx[g] for g in rng.choice(groups, len(groups))])
        if len(np.unique(y[pick])) < 2:
            continue
        ra = sens_spec(y[pick], uclm[f'p_{a}'].values[pick], ta)
        rb = sens_spec(y[pick], uclm[f'p_{b}'].values[pick], tb)
        dse.append(rb[0] - ra[0]); dsp.append(rb[1] - ra[1])
    tm_rows.append({'pair': f'{b} - {a}', 'thr_a': ta, 'thr_b': tb,
                    'sens_a': sa[0], 'spec_a': sa[1], 'sens_b': sb[0], 'spec_b': sb[1],
                    'spec_diff': sb[1] - sa[1],
                    'spec_ci': f"[{np.percentile(dsp, 2.5):.4f}, {np.percentile(dsp, 97.5):.4f}]",
                    'sens_diff': sb[0] - sa[0],
                    'sens_ci': f"[{np.percentile(dse, 2.5):.4f}, {np.percentile(dse, 97.5):.4f}]"})
tm = pd.DataFrame(tm_rows)

# --- Save and print ---------------------------------------------------------

boot.to_csv(OUT / 'sync_paired_bootstrap.csv', index=False)
fa_tab.to_csv(OUT / 'sync_bra_fibroadenoma.csv', index=False)
tm.to_csv(OUT / 'sync_threshold_matched.csv', index=False)
uclm.to_csv(OUT / 'uclm_predictions_four_models.csv')
bra_all.to_csv(OUT / 'bra_all_predictions_e7c_pair.csv')
boot.to_csv(DRIVE_RESULTS / 'sync_external_summary.csv', index=False)

pd.set_option('display.width', 200)
print("=" * 78)
print("(a)-(c) SUBJECT-LEVEL PAIRED BOOTSTRAP (2,000 replicates, rng 42)")
print("=" * 78)
print(boot.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nBUS-BRA FIBROADENOMA, zero-shot, development-validation threshold")
print(fa_tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n(d) THRESHOLD-MATCHED (validation sensitivity >= {SENS_TARGET:.2f}), BUS-UCLM")
print(tm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

zip_path = shutil.make_archive('/content/cell71_outputs', 'zip', OUT)
try:
    from google.colab import files
    files.download(zip_path)
except Exception as e:
    print(f"Download from the Colab file browser: {zip_path} ({e})")
