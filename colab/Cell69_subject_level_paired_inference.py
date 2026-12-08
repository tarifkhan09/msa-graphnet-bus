# Cell 69 - Subject-Level Paired Inference and Threshold-Matched Comparison
# Added in response to the v10 manuscript review. Nothing is trained or tuned.
#
# Why this cell exists. BUS-UCLM has 264 images from only 36 subjects
# (7.3 images per subject), and the BUS-BRA test partition has 280 images
# from fewer patients. The image-level DeLong and McNemar tests of Cell 67
# treat correlated images as independent. Here every comparison is repeated
# with the SUBJECT as the resampling unit:
#   (a) paired subject-level bootstrap of the AUROC difference E10 - E7c on
#       the same images (BUS-UCLM; BUS-BRA test partition)
#   (b) unpaired subject-level bootstrap of the E10 internal-minus-external
#       AUROC difference (pooled internal test vs BUS-UCLM)
#   (c) threshold-matched comparison: each model gets the threshold that
#       reaches sensitivity >= 0.80 on ITS OWN validation split (highest
#       specificity among those), applied unchanged to BUS-UCLM, with paired
#       subject-level bootstrap intervals for the sensitivity and specificity
#       differences.
#
# Setup: Cell R, then Cell 66b (model definitions) and the cells listed in
# Cell 67 for E7c inference on BUS-UCLM (11, 13, 14, 15, 17, 20, 22, 22b, 23,
# 25, 28, 31, 31b, 34) with the BUS-UCLM images present locally (Cell 62).
#
# Outputs: /content/cell69_outputs (zipped and downloaded)
#   subject_paired_bootstrap.csv   (a) and (b)
#   threshold_matched.csv          (c)
#   uclm_predictions_both.csv      per-image probabilities, both models

import json, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data as GeoData
from torch_geometric.loader import DataLoader as GeoDataLoader

required = ['MSAGraphNet', 'MULTISCALE_DIM', 'apply_transform', 'eval_transform',
            'IMAGENET_MEAN', 'IMAGENET_STD', 'DEVICE']
missing = [n for n in required if n not in globals()]
assert not missing, f"Missing: {missing}. Run the setup cells listed above."

SEEDS, N_BOOT, SENS_TARGET = [42, 43, 44], 2000, 0.80
RUNS = DRIVE_RESULTS / 'runs'
CACHE_DIR = DRIVE_ROOT / 'cache' / 'graphs'
OUT = Path('/content/cell69_outputs')
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
rng = np.random.default_rng(42)          # same seed as the Cell 65 bootstrap


def seed_mean(exp_id, split):
    fr = [pd.read_csv(RUNS / f'{exp_id}_seed{s}' / f'predictions_{split}.csv')
          .set_index('sample_id').sort_index() for s in SEEDS]
    return pd.DataFrame({'y_true': fr[0].y_true,
                         'y_prob': pd.concat([f.y_prob for f in fr], axis=1)
                         .mean(axis=1)})


# --- Data -----------------------------------------------------------------

merged = pd.read_csv(DRIVE_MANIFESTS / 'merged' / 'merged_manifest.csv')
uclm_meta = pd.read_csv(DRIVE_MANIFESTS / 'uclm_manifest.csv').set_index('sample_id')

# E10, pooled internal test and BUS-UCLM (saved by Cells 59 and 64)
e10_test = seed_mean('E10_merged', 'test').join(
    merged.set_index('sample_id')[['group_key', 'cohort', 'orig_id']])
e10_uclm = pd.read_csv(DRIVE_RESULTS / 'uclm_predictions.csv',
                       index_col=0).sort_index()

# E7c on BUS-UCLM: same inference code as Cell 67


def load_uclm_mask(path):
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    return a


class UCLMDataset(torch.utils.data.Dataset):
    def __init__(self, graphs, meta):
        self.graphs, self.meta = graphs, meta

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        g = self.graphs[idx]
        row = self.meta.loc[g['sample_id']]
        img = np.array(Image.open(row.image_path).convert('L'))
        msk = load_uclm_mask(row.mask_path)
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


uclm_graphs = torch.load(CACHE_DIR / 'uclm_proposed_v0.pt', weights_only=False)
loader = GeoDataLoader(UCLMDataset(uclm_graphs, uclm_meta), batch_size=16,
                       shuffle=False, num_workers=0)
seed_probs = []
for seed in SEEDS:
    model = MSAGraphNet(MULTISCALE_DIM, hidden=(320, 160, 96),
                        dropout=0.5, cnn_dim=256).to(DEVICE)
    model.load_state_dict(torch.load(RUNS / f'E7c_seed{seed}' / 'best.pt'))
    model.eval()
    probs, sids, ys = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            logits = model(batch.x, batch.edge_index, batch.batch, batch.image)
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            sids.extend(batch.sample_id)
            ys.append(batch.y.cpu().numpy())
    seed_probs.append(pd.Series(np.concatenate(probs), index=sids))
e7c_uclm = pd.DataFrame({'y_true': np.concatenate(ys),
                         'y_prob': pd.concat(seed_probs, axis=1).mean(axis=1)
                         .values}, index=sids).sort_index()

uclm = pd.DataFrame({'y_true': e10_uclm.y_true, 'p_E10': e10_uclm.y_prob,
                     'p_E7c': e7c_uclm.y_prob}).join(uclm_meta[['group_key']])
assert (e10_uclm.index == e7c_uclm.index).all()
assert (e10_uclm.y_true.values == e7c_uclm.y_true.values).all()

# BUS-BRA test partition (280 images): E7c zero-shot, E10 internal test
bra = e10_test[e10_test.cohort == 'bus_bra'].copy()
e7c_bra_all = pd.read_csv(DRIVE_RESULTS / 'external_predictions_E7c.csv'
                          ).set_index('sample_id')
bra['p_E7c'] = e7c_bra_all.loc[bra.orig_id, 'y_prob'].values
bra = bra.rename(columns={'y_prob': 'p_E10'})
assert len(bra) == 280

# Reproduce the published point estimates before adding anything new
chk = {'E10 BUS-UCLM': (roc_auc_score(uclm.y_true, uclm.p_E10), 0.8747),
       'E7c BUS-UCLM': (roc_auc_score(uclm.y_true, uclm.p_E7c), 0.7907),
       'E10 BUS-BRA test': (roc_auc_score(bra.y_true, bra.p_E10), 0.9175),
       'E7c BUS-BRA test': (roc_auc_score(bra.y_true, bra.p_E7c), 0.7005),
       'E10 pooled test': (roc_auc_score(e10_test.y_true, e10_test.y_prob), 0.9293)}
for k, (got, want) in chk.items():
    assert abs(got - want) < 5e-4, (k, got, want)
print("Published point estimates reproduced:", {k: round(v[0], 4) for k, v in chk.items()})


# --- (a) Paired subject-level bootstrap of the AUROC difference -----------

def paired_boot(df, n_boot=N_BOOT):
    groups = df.group_key.unique()
    idx = {g: np.where(df.group_key.values == g)[0] for g in groups}
    y, p1, p2 = df.y_true.values, df.p_E7c.values, df.p_E10.values
    d = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])
        if len(np.unique(y[pick])) < 2:
            continue
        d.append(roc_auc_score(y[pick], p2[pick]) - roc_auc_score(y[pick], p1[pick]))
    d = np.array(d)
    obs = roc_auc_score(y, p2) - roc_auc_score(y, p1)
    p_two = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {'subjects': len(groups), 'images': len(df), 'delta_auroc': obs,
            'ci_low': np.percentile(d, 2.5), 'ci_high': np.percentile(d, 97.5),
            'boot_p_two_sided': p_two, 'valid_reps': len(d)}


rows = [{'comparison': 'E10 - E7c, BUS-UCLM (paired)', **paired_boot(uclm)},
        {'comparison': 'E10 - E7c, BUS-BRA test partition (paired)', **paired_boot(bra)}]


# --- (b) Unpaired subject-level bootstrap: E10 internal minus external -----

def cluster_auc_samples(y, p, g, n_boot=N_BOOT):
    groups = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in groups}
    out = []
    while len(out) < n_boot:
        pick = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if len(np.unique(y[pick])) == 2:
            out.append(roc_auc_score(y[pick], p[pick]))
    return np.array(out)


a_int = cluster_auc_samples(e10_test.y_true.values, e10_test.y_prob.values,
                            e10_test.group_key.values)
a_ext = cluster_auc_samples(uclm.y_true.values, uclm.p_E10.values,
                            uclm.group_key.values)
diff = a_int - a_ext
obs = (roc_auc_score(e10_test.y_true, e10_test.y_prob)
       - roc_auc_score(uclm.y_true, uclm.p_E10))
rows.append({'comparison': 'E10 internal - BUS-UCLM (unpaired)',
             'subjects': f"{e10_test.group_key.nunique()} / {uclm.group_key.nunique()}",
             'images': f"{len(e10_test)} / {len(uclm)}", 'delta_auroc': obs,
             'ci_low': np.percentile(diff, 2.5), 'ci_high': np.percentile(diff, 97.5),
             'boot_p_two_sided': min(1.0, 2 * (diff <= 0).mean()),
             'valid_reps': len(diff)})
boot = pd.DataFrame(rows)
boot.to_csv(OUT / 'subject_paired_bootstrap.csv', index=False)


# --- (c) Threshold-matched comparison at validation sensitivity >= 0.80 ----

def thr_for_sens(y, p, target=SENS_TARGET):
    """Highest-specificity threshold whose sensitivity is >= target."""
    best = None
    for t in np.unique(p):
        pred = p >= t
        sens = pred[y == 1].mean()
        spec = (~pred[y == 0]).mean()
        if sens >= target and (best is None or spec > best[1]):
            best = (t, spec)
    return float(best[0])


thr = {'E7c': thr_for_sens(*seed_mean('E7c', 'val')[['y_true', 'y_prob']].values.T),
       'E10': thr_for_sens(*seed_mean('E10_merged', 'val')[['y_true', 'y_prob']].values.T)}


def sens_spec(y, p, t):
    pred = p >= t
    return pred[y == 1].mean(), (~pred[y == 0]).mean()


y = uclm.y_true.values
se7, sp7 = sens_spec(y, uclm.p_E7c.values, thr['E7c'])
se10, sp10 = sens_spec(y, uclm.p_E10.values, thr['E10'])
groups = uclm.group_key.unique()
gidx = {g: np.where(uclm.group_key.values == g)[0] for g in groups}
dse, dsp = [], []
for _ in range(N_BOOT):
    pick = np.concatenate([gidx[g] for g in rng.choice(groups, len(groups))])
    yb = y[pick]
    if len(np.unique(yb)) < 2:
        continue
    a = sens_spec(yb, uclm.p_E7c.values[pick], thr['E7c'])
    b = sens_spec(yb, uclm.p_E10.values[pick], thr['E10'])
    dse.append(b[0] - a[0]); dsp.append(b[1] - a[1])
tm = pd.DataFrame([
    {'model': 'E7c', 'threshold': thr['E7c'], 'sensitivity': se7, 'specificity': sp7},
    {'model': 'E10', 'threshold': thr['E10'], 'sensitivity': se10, 'specificity': sp10},
    {'model': 'E10 - E7c', 'threshold': np.nan,
     'sensitivity': se10 - se7, 'specificity': sp10 - sp7,
     'sens_ci': f"[{np.percentile(dse, 2.5):.4f}, {np.percentile(dse, 97.5):.4f}]",
     'spec_ci': f"[{np.percentile(dsp, 2.5):.4f}, {np.percentile(dsp, 97.5):.4f}]"}])
tm.to_csv(OUT / 'threshold_matched.csv', index=False)
uclm.to_csv(OUT / 'uclm_predictions_both.csv')

pd.set_option('display.width', 160)
print("\n(a)/(b) SUBJECT-LEVEL BOOTSTRAP (2,000 replicates, rng 42)")
print(boot.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\n(c) THRESHOLD-MATCHED (validation sensitivity >= {SENS_TARGET:.2f}), BUS-UCLM")
print(tm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

zip_path = shutil.make_archive('/content/cell69_outputs', 'zip', OUT)
try:
    from google.colab import files
    files.download(zip_path)
except Exception as e:
    print(f"Download from the Colab file browser: {zip_path} ({e})")
