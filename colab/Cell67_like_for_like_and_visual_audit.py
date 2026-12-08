# Cell 67 - Like-for-Like Transfer Analysis and Reviewer Visuals
# Added after the v8 visual audit. Everything here re-uses models, caches and
# prediction files already on Drive. Nothing is trained or tuned, and no
# threshold is changed: each model keeps the Youden threshold it was given on
# its own validation split (E7c 0.4992 from Cell 51, E10 0.6873 from Cell 64).
#
# Why this cell exists. The v8 paper compared E7c's internal score with its
# score on all 1,875 BUS-BRA images, and E10's internal score with its score
# on BUS-UCLM. Those are different image sets, so the two "gaps" were not
# like-for-like. Here both models are scored on the SAME images:
#   (a) the 280-image BUS-BRA test partition (E7c never saw BUS-BRA; E10 was
#       trained on other BUS-BRA patients - group-disjoint split, Cell 57)
#   (b) the 264-image BUS-UCLM cohort (unseen by both models)
# E7c is NOT scored on the merged Centre-A test partition: the Centre-A-only
# split (985/218/215) and the merged split (1,000/209/209) were drawn
# separately, so some merged-test images may be in E7c's training data.
#
# Setup: same cells as Cell 64 (R, 11, 13, 14, 15, 17, 20, 22, 22b, 23, 25,
# 28, 31, 31b, 34) and the BUS-UCLM images present locally (Cell 62).
#
# Outputs (Drive):
#   results/like_for_like_transfer.csv     paired AUROC / accuracy table
#   results/like_for_like_family.csv       per-family accuracy with 95% CI
#   results/like_for_like_predictions.csv  per-image probabilities, both models
#   results/roc_points.csv                 ROC curves for the paper figure
#   results/reliability_bins.csv           reliability diagram bins
#   results/split_class_counts.csv         class counts per partition
#   results/ablation_dispersion.csv        Table 4 mean +/- SD per row
#   results/attention_overlay.npz          per-superpixel attention maps
#   results/attention_share_test.csv       lesion attention share, whole test set
#   figures/attention_overlay.pdf          lambda = 0 vs lambda = 1 examples

import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch_geometric.data import Data as GeoData
from torch_geometric.loader import DataLoader as GeoDataLoader
import matplotlib.pyplot as plt

required = ['MSAGraphNet', 'AlignedGATv2', 'MULTISCALE_DIM', 'apply_transform',
            'eval_transform', 'IMAGENET_MEAN', 'IMAGENET_STD', 'compute_slic',
            'build_graph_loaders', 'load_pair', 'DEVICE']
missing = [n for n in required if n not in globals()]
assert not missing, f"Missing: {missing}. Run the setup cells listed above."

E5B_HIDDEN = (320, 160, 96)
SEEDS = [42, 43, 44]
RUNS = DRIVE_RESULTS / 'runs'
CACHE_DIR = DRIVE_ROOT / 'cache' / 'graphs'
rng = np.random.default_rng(2024)

# Outputs are written to Colab local disk first (Drive may be full), then
# copied to Drive if there is space, and finally zipped for download.
OUT_RESULTS = Path('/content/cell67_outputs/results')
OUT_FIGURES = Path('/content/cell67_outputs/figures')
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_FIGURES.mkdir(parents=True, exist_ok=True)

# Thresholds are read back from the cells that set them, not re-derived.
ext_res = pd.read_csv(DRIVE_RESULTS / 'external_results.csv')
THR_E7C = float(ext_res.loc[ext_res.exp_id == 'E7c', 'threshold'].iloc[0])
THR_E10 = float(json.loads(
    (DRIVE_RESULTS / 'uclm_external_results.json').read_text())['threshold'])

print("=" * 78)
print("LIKE-FOR-LIKE TRANSFER ANALYSIS")
print("=" * 78)
print(f"  E7c threshold (Centre-A validation, Cell 51) : {THR_E7C:.4f}")
print(f"  E10 threshold (merged validation, Cell 64)   : {THR_E10:.4f}")


# --- Helpers --------------------------------------------------------------

def point(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {'n': len(y), 'n_mal': int(y.sum()),
            'auroc': roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            'accuracy': (tp + tn) / len(y), 'sensitivity': sens,
            'specificity': spec, 'balanced_acc': np.nanmean([sens, spec]),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_delong(y, p1, p2):
    """DeLong test for two correlated AUROCs on the same images
    (Sun & Xu 2014 fast implementation). Returns auc1, auc2, z, p."""
    y = np.asarray(y).astype(int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)

    def midrank(x):
        o = np.argsort(x); xs = x[o]
        r = np.zeros(len(x)); i = 0
        while i < len(x):
            j = i
            while j < len(x) and xs[j] == xs[i]:
                j += 1
            r[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        out = np.empty(len(x)); out[o] = r
        return out

    aucs, v01, v10 = [], [], []
    for p in (np.asarray(p1), np.asarray(p2)):
        tx, ty, tz = midrank(p[pos]), midrank(p[neg]), midrank(p[np.r_[pos, neg]])
        auc = tz[:m].sum() / (m * n) - (m + 1) / (2 * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[1] - aucs[0]) / np.sqrt(var)
    return aucs[0], aucs[1], float(z), float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(c1, c2):
    """Exact McNemar test on paired correct/incorrect vectors."""
    b = int(((c1 == 1) & (c2 == 0)).sum())
    c = int(((c1 == 0) & (c2 == 1)).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def seed_mean(exp_id, split):
    fr = [pd.read_csv(RUNS / f'{exp_id}_seed{s}' / f'predictions_{split}.csv')
          .set_index('sample_id').sort_index() for s in SEEDS]
    return pd.DataFrame({'y_true': fr[0].y_true,
                         'y_prob': pd.concat([f.y_prob for f in fr], axis=1)
                         .mean(axis=1)})


# --- Data -----------------------------------------------------------------

merged = pd.read_csv(DRIVE_MANIFESTS / 'merged' / 'merged_manifest.csv')
bra_meta = pd.read_csv(DRIVE_MANIFESTS / 'external_manifest.csv').set_index('sample_id')
uclm = pd.read_csv(DRIVE_MANIFESTS / 'uclm_manifest.csv')

bra_test = merged[(merged.split == 'test') & (merged.cohort == 'bus_bra')]
bra_ids = bra_test.orig_id.values                     # BUS-BRA naming
assert len(bra_test) == 280, len(bra_test)

# E7c on BUS-BRA: already scored on all 1,875 images by Cell 51
e7c_bra_all = pd.read_csv(DRIVE_RESULTS / 'external_predictions_E7c.csv'
                          ).set_index('sample_id')
e7c_bra = e7c_bra_all.loc[bra_ids]

# E10 on the same 280 images: its own internal test predictions
e10_test = seed_mean('E10_merged', 'test')
e10_bra = e10_test.loc[bra_test.sample_id.values]
e10_bra.index = bra_ids
assert (e10_bra.y_true.values == e7c_bra.y_true.values).all()

# Sanity: reproduce the published numbers before adding new ones
assert abs(roc_auc_score(e7c_bra_all.y_true, e7c_bra_all.y_prob) - 0.6941) < 5e-4
assert abs(roc_auc_score(e10_test.y_true, e10_test.y_prob) - 0.9293) < 5e-4


# --- E7c on BUS-UCLM (the one new inference in this cell) -----------------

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
loader = GeoDataLoader(UCLMDataset(uclm_graphs, uclm.set_index('sample_id')),
                       batch_size=16, shuffle=False, num_workers=0)

seed_probs = []
for seed in SEEDS:
    model = MSAGraphNet(MULTISCALE_DIM, hidden=E5B_HIDDEN,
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
    print(f"  E7c seed {seed} on BUS-UCLM: done")

e7c_uclm = pd.DataFrame({'y_true': np.concatenate(ys),
                         'y_prob': pd.concat(seed_probs, axis=1).mean(axis=1)
                         .values}, index=sids).sort_index()
e10_uclm = pd.read_csv(DRIVE_RESULTS / 'uclm_predictions.csv',
                       index_col=0).sort_index()
assert (e10_uclm.index == e7c_uclm.index).all()
assert abs(roc_auc_score(e10_uclm.y_true, e10_uclm.y_prob) - 0.8747) < 5e-4


# --- Paired comparison table ---------------------------------------------

rows = []
e7c_int = seed_mean('E7c', 'test')                    # Centre-A test, n = 215
rows.append({'cohort': 'Centre A internal test (E7c split)', 'model': 'E7c',
             'role': 'internal', **point(e7c_int.y_true.values,
                                         e7c_int.y_prob.values, THR_E7C)})
print(f"  Check: E7c Centre-A ensemble accuracy at {THR_E7C:.4f} = "
      f"{rows[0]['accuracy']:.4f} (paper: 0.8837)")
rows.append({'cohort': 'Merged internal test', 'model': 'E10',
             'role': 'internal', **point(e10_test.y_true.values,
                                         e10_test.y_prob.values, THR_E10)})

pairs = [('BUS-BRA test partition (280)', e7c_bra, e10_bra,
          'unseen centre', 'seen centre, unseen patients'),
         ('BUS-UCLM (264)', e7c_uclm, e10_uclm, 'unseen centre', 'unseen centre')]

tests = []
for name, a, b, role_a, role_b in pairs:
    y = a.y_true.values
    rows.append({'cohort': name, 'model': 'E7c', 'role': role_a,
                 **point(y, a.y_prob.values, THR_E7C)})
    rows.append({'cohort': name, 'model': 'E10', 'role': role_b,
                 **point(y, b.y_prob.values, THR_E10)})
    auc1, auc2, z, p = paired_delong(y, a.y_prob.values, b.y_prob.values)
    c1 = ((a.y_prob.values >= THR_E7C).astype(int) == y).astype(int)
    c2 = ((b.y_prob.values >= THR_E10).astype(int) == y).astype(int)
    nb, nc, pm = mcnemar_exact(c1, c2)
    tests.append({'cohort': name, 'auroc_E7c': auc1, 'auroc_E10': auc2,
                  'delta': auc2 - auc1, 'delong_z': z, 'delong_p': p,
                  'only_E7c_correct': nb, 'only_E10_correct': nc,
                  'mcnemar_p': pm})

tab = pd.DataFrame(rows)
tst = pd.DataFrame(tests)

print("\n" + "=" * 78)
print("SAME IMAGES, BOTH MODELS")
print("=" * 78)
print(f"  {'cohort':<36}{'model':<6}{'n':>5}{'AUROC':>8}{'acc':>8}"
      f"{'sens':>8}{'spec':>8}{'bal':>8}")
print("  " + "-" * 87)
for r in tab.itertuples():
    print(f"  {r.cohort:<36}{r.model:<6}{r.n:>5}{r.auroc:>8.4f}"
          f"{r.accuracy:>8.4f}{r.sensitivity:>8.4f}{r.specificity:>8.4f}"
          f"{r.balanced_acc:>8.4f}")
print("\n  Paired tests (E10 minus E7c, same images):")
for r in tst.itertuples():
    print(f"    {r.cohort:<30} dAUROC {r.delta:+.4f}  DeLong z {r.delong_z:.3f} "
          f"p {r.delong_p:.4g}  | McNemar {r.only_E7c_correct} vs "
          f"{r.only_E10_correct}, p {r.mcnemar_p:.4g}")

# Full-cohort balanced accuracy, for the numbers already in the paper
for nm, df_, t in [('E7c, all 1,875 BUS-BRA', e7c_bra_all, THR_E7C)]:
    m = point(df_.y_true.values, df_.y_prob.values, t)
    print(f"\n  {nm}: balanced accuracy {m['balanced_acc']:.4f} "
          f"(sens {m['sensitivity']:.4f}, spec {m['specificity']:.4f})")


# --- Lesion family on the 280 images, paired -----------------------------

SOLID_BENIGN = ['fibroadenoma', 'intraductal papilloma', 'sclerosing adenosis',
                'hyperplasia', 'fibrocystic changes', 'adenosis',
                'fibroadenomatoid', 'phyllodes']
CYSTIC = ['cyst', 'cystic', 'abscess', 'galactocele', 'seroma', 'hematoma']

hist = bra_meta.loc[bra_ids, 'histology'].astype(str).str.lower().values
y = e7c_bra.y_true.values
c7 = ((e7c_bra.y_prob.values >= THR_E7C).astype(int) == y).astype(int)
c10 = ((e10_bra.y_prob.values >= THR_E10).astype(int) == y).astype(int)


def family(h, lab):
    if lab == 1:
        return 'malignant'
    if h == 'fibroadenoma':
        return 'fibroadenoma'
    if any(c in h for c in CYSTIC):
        return 'benign, cystic'
    if any(s in h for s in SOLID_BENIGN):
        return 'benign, other solid'
    return 'benign, other'


fam = np.array([family(h, l) for h, l in zip(hist, y)])
frows = []
for f in ['fibroadenoma', 'benign, other solid', 'benign, cystic',
          'benign, other', 'malignant']:
    sel = fam == f
    n = int(sel.sum())
    if n == 0:
        continue
    k7, k10 = int(c7[sel].sum()), int(c10[sel].sum())
    nb, nc, pm = mcnemar_exact(c7[sel], c10[sel])
    frows.append({'family': f, 'n': n,
                  'acc_E7c': k7 / n, 'ci_E7c': wilson(k7, n),
                  'acc_E10': k10 / n, 'ci_E10': wilson(k10, n),
                  'correct_E7c': k7, 'correct_E10': k10, 'mcnemar_p': pm})
famdf = pd.DataFrame(frows)

print("\n" + "=" * 78)
print("BY LESION FAMILY, BUS-BRA TEST PARTITION (same images, both models)")
print("=" * 78)
for r in famdf.itertuples():
    print(f"  {r.family:<22}n={r.n:<4} E7c {r.acc_E7c:.4f} "
          f"[{r.ci_E7c[0]:.3f},{r.ci_E7c[1]:.3f}]  E10 {r.acc_E10:.4f} "
          f"[{r.ci_E10[0]:.3f},{r.ci_E10[1]:.3f}]  McNemar p {r.mcnemar_p:.3g}")

# Per-family accuracy with 95% Wilson CI on all 1,875 BUS-BRA images, four
# models trained on Centre A (replaces mean probability in Table 8). Same
# predictions and thresholds as Cells 51 and 53.
fam4_rows = []
fam_all = np.array([family(str(h).lower(), int(l)) for h, l in
                    zip(bra_meta.histology, bra_meta.label)])
fam_all = pd.Series(fam_all, index=bra_meta.index)
for exp_id in ['E1', 'E4', 'E5b', 'E7c']:
    pr = pd.read_csv(DRIVE_RESULTS / f'external_predictions_{exp_id}.csv'
                     ).set_index('sample_id')
    thr = float(ext_res.loc[ext_res.exp_id == exp_id, 'threshold'].iloc[0])
    corr = ((pr.y_prob >= thr).astype(int) == pr.y_true).astype(int)
    for f in ['benign, cystic', 'fibroadenoma', 'benign, other solid',
              'benign, other', 'malignant']:
        ids = fam_all.index[fam_all == f]
        k, n = int(corr.loc[ids].sum()), len(ids)
        lo, hi = wilson(k, n)
        fam4_rows.append({'model': exp_id, 'family': f, 'n': n, 'correct': k,
                          'accuracy': k / n, 'ci_lo': lo, 'ci_hi': hi})
fam4 = pd.DataFrame(fam4_rows)
print("\n" + "=" * 78)
print("ACCURACY BY LESION FAMILY, ALL BUS-BRA (Centre-A models, 95% Wilson CI)")
print("=" * 78)
print(fam4.pivot(index='family', columns='model', values='accuracy').round(4))
for r in fam4.itertuples():
    print(f"  {r.model:<4}{r.family:<22}n={r.n:<5}{r.accuracy:.4f} "
          f"[{r.ci_lo:.4f}, {r.ci_hi:.4f}]")
fam4.to_csv(OUT_RESULTS / 'family_accuracy_ci.csv', index=False)

# Family composition of the whole BUS-BRA cohort (for the Methods text)
allfam = pd.Series([family(str(h).lower(), int(l)) for h, l in
                    zip(bra_meta.histology, bra_meta.label)]).value_counts()
print("\n  Whole BUS-BRA cohort by family:", allfam.to_dict())


# --- Class counts per partition ------------------------------------------

cc = []
for nm in ['train', 'val', 'test']:
    d = pd.read_csv(DRIVE_MANIFESTS / f'{nm}.csv')
    cc.append({'split_set': 'Centre A only', 'partition': nm, 'n': len(d),
               'benign': int((d.label == 0).sum()),
               'malignant': int((d.label == 1).sum())})
for (coh, nm), d in merged.groupby(['cohort', 'split']):
    cc.append({'split_set': f'merged / {coh}', 'partition': nm, 'n': len(d),
               'benign': int((d.label == 0).sum()),
               'malignant': int((d.label == 1).sum())})
ccdf = pd.DataFrame(cc)
print("\n" + "=" * 78)
print("CLASS COUNTS PER PARTITION")
print("=" * 78)
print(ccdf.to_string(index=False))


# --- Ablation dispersion (Table 4) ----------------------------------------
# Read back from each run's metrics.json. SD uses np.std (ddof = 0), the
# convention of summarise() in Cell 15, so every row of Table 4 is on one basis.

abl = []
for label, exp_id in [('E2', 'E2'), ('E3', 'E3'), ('E4', 'E4'), ('E5b', 'E5b'),
                      ('E6', 'E6_lam1'), ('E7', 'E7'), ('E7c', 'E7c')]:
    vals = {k: [] for k in ['auroc', 'accuracy', 'sensitivity', 'specificity']}
    for s in SEEDS:
        f = RUNS / f'{exp_id}_seed{s}' / 'metrics.json'
        if f.exists():
            t = json.loads(f.read_text())['test']
            for k in vals:
                vals[k].append(float(t[k]))
    row = {'id': label, 'run': exp_id, 'n_seeds': len(vals['auroc'])}
    for k, v in vals.items():
        row[f'{k}_mean'] = float(np.mean(v)) if v else np.nan
        row[f'{k}_sd'] = float(np.std(v)) if v else np.nan
    abl.append(row)
# E6 (lambda = 1): the per-seed run folders were overwritten when Cell 31
# was re-run (it deletes results/runs/E6_lam* first). The three-seed values
# reported in Table 4 survive in results/E6_lambda_sweep_3seed.csv (Cell 33).
sw = pd.read_csv(DRIVE_RESULTS / 'E6_lambda_sweep_3seed.csv')
sw1 = sw[sw['lambda'] == 1.0]
for r_ in abl:
    if r_['id'] == 'E6':
        r_.update({'run': 'E6_lambda_sweep_3seed.csv', 'n_seeds': len(sw1),
                   'auroc_mean': float(sw1.test_auroc.mean()),
                   'auroc_sd': float(np.std(sw1.test_auroc)),
                   **{f'{k}_{t}': np.nan for k in
                      ['accuracy', 'sensitivity', 'specificity']
                      for t in ['mean', 'sd']}})
abl = pd.DataFrame(abl)
print("\n" + "=" * 78)
print("ABLATION, CENTRE A TEST (mean +/- SD over seeds, ddof = 0)")
print("=" * 78)
for r in abl.itertuples():
    print(f"  {r.id:<5}{r.run:<9} n={r.n_seeds}  AUROC {r.auroc_mean:.4f} +/- "
          f"{r.auroc_sd:.4f}  acc {r.accuracy_mean:.4f}  sens "
          f"{r.sensitivity_mean:.4f}  spec {r.specificity_mean:.4f}")


# --- ROC points and reliability bins -------------------------------------

curves = {'E7c, Centre A test': e7c_int, 'E10, merged test': e10_test,
          'E7c, BUS-BRA test': e7c_bra, 'E10, BUS-BRA test': e10_bra,
          'E7c, BUS-UCLM': e7c_uclm, 'E10, BUS-UCLM': e10_uclm}
roc_rows, rel_rows = [], []
edges = np.linspace(0, 1, 11)
for nm, d in curves.items():
    fpr, tpr, _ = roc_curve(d.y_true, d.y_prob)
    roc_rows += [{'curve': nm, 'fpr': a, 'tpr': b} for a, b in zip(fpr, tpr)]
    idx = np.clip(np.digitize(d.y_prob, edges) - 1, 0, 9)
    for b in range(10):
        s = idx == b
        if s.sum():
            rel_rows.append({'curve': nm, 'bin': b, 'n': int(s.sum()),
                             'mean_prob': float(d.y_prob[s].mean()),
                             'frac_malignant': float(d.y_true[s].mean())})
rel = pd.DataFrame(rel_rows)
ece = rel.assign(w=lambda r: r.n / r.groupby('curve').n.transform('sum'))
ece = (ece.w * (ece.mean_prob - ece.frac_malignant).abs()).groupby(ece.curve).sum()
print("\n  ECE (10 bins):", {k: round(v, 4) for k, v in ece.items()})


# --- Save -----------------------------------------------------------------

tab.to_csv(OUT_RESULTS / 'like_for_like_transfer.csv', index=False)
tst.to_csv(OUT_RESULTS / 'like_for_like_tests.csv', index=False)
famdf.to_csv(OUT_RESULTS / 'like_for_like_family.csv', index=False)
pd.DataFrame({'y_true': e7c_bra.y_true, 'p_E7c': e7c_bra.y_prob,
              'p_E10': e10_bra.y_prob.values, 'family': fam}).to_csv(
    DRIVE_RESULTS / 'like_for_like_predictions_busbra.csv')
pd.DataFrame({'y_true': e7c_uclm.y_true, 'p_E7c': e7c_uclm.y_prob,
              'p_E10': e10_uclm.y_prob.values}).to_csv(
    DRIVE_RESULTS / 'like_for_like_predictions_uclm.csv')
pd.DataFrame(roc_rows).to_csv(OUT_RESULTS / 'roc_points.csv', index=False)
rel.to_csv(OUT_RESULTS / 'reliability_bins.csv', index=False)
ccdf.to_csv(OUT_RESULTS / 'split_class_counts.csv', index=False)

abl.to_csv(OUT_RESULTS / 'ablation_dispersion.csv', index=False)
print("\n  Saved (local): results/like_for_like_*.csv, family_accuracy_ci.csv,")
print("  roc_points.csv, reliability_bins.csv, split_class_counts.csv,")
print("  ablation_dispersion.csv")



# --- Attention overlays: lambda = 0 vs lambda = 1 ------------------------
# NOTE: the seed-42 E6_lam0 / E6_lam1 checkpoints now on Drive are the ones
# written by the latest run of Cell 31, not those measured in Cell 32 for
# Table 5. Lesion shares are therefore re-measured here on the same
# checkpoints that are drawn, so the figure is self-consistent.
# Same architecture (AlignedGATv2), same seed, Centre A test split. Examples
# are drawn by a fixed rule (random_state 0, two benign, two malignant), not
# picked by eye. The whole-test-set lesion share is reported alongside.

test_df = pd.read_csv(DRIVE_MANIFESTS / 'test.csv').set_index('sample_id')
_, _, te_loader = build_graph_loaders('proposed', batch_size=1, seed=42)

for lam in [0, 1]:
    ck = RUNS / f'E6_lam{lam}_seed42' / 'best.pt'
    print(f"  checkpoint lambda={lam}: {ck.exists()}  {ck}")
att_models = {}
for lam in [0, 1]:
    m_ = AlignedGATv2(MULTISCALE_DIM, hidden=E5B_HIDDEN).to(DEVICE)
    m_.load_state_dict(torch.load(RUNS / f'E6_lam{lam}_seed42' / 'best.pt'))
    m_.eval()
    att_models[lam] = m_

share_rows, att_store = [], {}
with torch.no_grad():
    for batch in te_loader:
        batch = batch.to(DEVICE)
        sid = batch.sample_id[0]
        les = (batch.overlap > 0.5).cpu().numpy()
        rec = {'sample_id': sid, 'label': int(batch.y.item())}
        for lam, m_ in att_models.items():
            _, sal = m_(batch.x, batch.edge_index, batch.batch,
                        need_saliency=True)
            a = torch.softmax(sal, dim=0).cpu().numpy()
            rec[f'lesion_share_lam{lam}'] = float(a[les].sum()) if les.any() else np.nan
            att_store[(sid, lam)] = a
        rec['overlap'] = batch.overlap.cpu().numpy()
        share_rows.append(rec)

share = pd.DataFrame([{k: v for k, v in r.items() if k != 'overlap'}
                      for r in share_rows])
print("\n  Lesion attention share, Centre A test (mean, median):")
for lam in [0, 1]:
    s = share[f'lesion_share_lam{lam}'].dropna()
    print(f"    lambda={lam}: mean {s.mean():.4f}  median {s.median():.4f}  n={len(s)}")
_ok = share[['lesion_share_lam0', 'lesion_share_lam1']].dropna()
w = stats.wilcoxon(_ok.lesion_share_lam1, _ok.lesion_share_lam0)
print(f"    Wilcoxon signed-rank p = {w.pvalue:.3g}")

pick = pd.concat([share[share.label == 0].sample(2, random_state=0),
                  share[share.label == 1].sample(2, random_state=0)])
npz, fig_rows = {}, []
fig, axes = plt.subplots(4, 3, figsize=(7.0, 9.4))
for i, sid in enumerate(pick.sample_id):
    row = test_df.loc[sid]
    img, msk = load_pair(row)
    img_a, msk_a = apply_transform(img, msk, eval_transform)
    seg = compute_slic(img_a)
    ids = np.unique(seg)
    a0, a1 = att_store[(sid, 0)], att_store[(sid, 1)]
    if len(ids) != len(a0):
        print(f"  {sid}: node/segment mismatch, skipped")
        continue
    lut = {s: j for j, s in enumerate(ids)}
    pos = np.vectorize(lut.get)(seg)
    npz[f'{sid}_img'] = img_a; npz[f'{sid}_mask'] = msk_a
    npz[f'{sid}_seg'] = seg
    npz[f'{sid}_att0'] = a0; npz[f'{sid}_att1'] = a1
    vmax = max(a0.max(), a1.max())
    lab = 'malignant' if int(row.label) == 1 else 'benign'
    axes[i, 0].imshow(img_a, cmap='gray')
    axes[i, 0].contour(msk_a > 127, levels=[0.5], colors='yellow', linewidths=0.8)
    axes[i, 0].set_ylabel(lab, fontsize=9)
    for j, a in [(1, a0), (2, a1)]:
        axes[i, j].imshow(img_a, cmap='gray')
        axes[i, j].imshow(a[pos], cmap='inferno', alpha=0.55, vmin=0, vmax=vmax)
        axes[i, j].contour(msk_a > 127, levels=[0.5], colors='cyan',
                           linewidths=0.6)
        sh = share.set_index('sample_id').loc[sid, f'lesion_share_lam{j - 1}']
        axes[i, j].set_title(f'lesion share {sh:.2f}', fontsize=8)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
for j, t in enumerate(['image + mask', r'$\lambda=0$', r'$\lambda=1$']):
    axes[0, j].set_title(t + '\n' + axes[0, j].get_title(), fontsize=9)
plt.tight_layout()
plt.savefig(OUT_FIGURES / 'attention_overlay.pdf', bbox_inches='tight')
plt.show()


share.to_csv(OUT_RESULTS / 'attention_share_test.csv', index=False)
np.savez_compressed(OUT_RESULTS / 'attention_overlay.npz', **npz)
print("  Saved: results/attention_share_test.csv, attention_overlay.npz,")
print("         figures/attention_overlay.pdf")
print("=" * 78)


# --- Copy to Drive (if space) and download --------------------------------
import shutil
for src, dst in [(OUT_RESULTS, DRIVE_RESULTS), (OUT_FIGURES, DRIVE_FIGURES)]:
    for f in src.iterdir():
        try:
            shutil.copy(f, dst / f.name)
        except OSError as e:
            print(f"  Drive copy failed for {f.name}: {e}")
zip_path = shutil.make_archive('/content/cell67_outputs', 'zip', '/content/cell67_outputs')
print(f"\n  All outputs zipped: {zip_path}")
try:
    from google.colab import files
    files.download(zip_path)
except Exception as e:
    print(f"  Download it from the Colab file browser (/content). ({e})")
