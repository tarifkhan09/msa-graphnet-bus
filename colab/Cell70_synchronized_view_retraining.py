# Cell 70 - Synchronized-View Retraining (E7c_sync, E10_sync)
# Added after the v11 code audit. Fixes a training-time inconsistency.
#
# The bug. During training, FusionDataset (Cell 34, E7/E7c) and MergedDataset
# (Cell 59, E10) drew a cached graph variant v (augmentation baked in when the
# cache was built) but produced the CNN-branch image with a NEW, independent
# call to train_transform. For v = 1..4 the two branches therefore saw
# different geometric and intensity augmentations of the same image, although
# the paper (Methods) states that both views share one augmentation. Variant 0,
# validation, test and every external evaluation are unaugmented and were not
# affected; only training was.
#
# The fix. For every training image and variant v = 1..4 the augmented image
# is generated ONCE with a per-(image, variant) seed, the graph is built from
# that exact image, and the image itself is stored with the graph. The CNN
# branch reads the stored image, so both branches see the identical view.
# Variant 0 (unaugmented) reuses the original cache, which was already
# consistent.
#
# Everything else is unchanged: architecture, hyperparameters (read from the
# original runs' config.json and asserted equal), seeds 42/43/44, splits,
# class weights, early stopping and model selection on validation AUROC.
# New run IDs (E7c_sync, E10_sync) and a new cache folder (cache/graphs_sync),
# so no original result is touched.
#
# Setup (no training cells): R, 11, 13, 14, 15, 17, 22, 22b, 23, 25, 66b.
# Needs the development images (BUS_UC_AND_BUSI.zip, extracted by Cell R) and
# BUS-BRA (BUSBRA_External.zip, extracted below).
#
# Run time on a T4: about 40 min for the cache, then roughly 15 min per E7c
# seed and 35 min per E10 seed. Finished shards and runs are skipped on rerun.

import json, time, zlib, random, shutil, zipfile, copy
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from tqdm.auto import tqdm
from torch_geometric.data import Data as GeoData
from torch_geometric.loader import DataLoader as GeoDataLoader

required = ['MSAGraphNet', 'MULTISCALE_DIM', 'build_graph', 'proposed_node_features',
            'apply_transform', 'train_transform', 'eval_transform', 'load_pair',
            'IMAGENET_MEAN', 'IMAGENET_STD', 'compute_metrics', 'select_threshold',
            'make_run_dir', 'set_seed', 'class_weights', 'train_df', 'val_df',
            'test_df', 'NODE_LESION_THRESHOLD', 'DEVICE']
missing = [n for n in required if n not in globals()]
assert not missing, f"Missing: {missing}. Run R, 11, 13, 14, 15, 17, 22, 22b, 23, 25, 66b."

SEEDS = [42, 43, 44]
VARIANTS_AUG = [1, 2, 3, 4]
N_TRAIN_VARIANTS = 5
RUNS = DRIVE_RESULTS / 'runs'
CACHE_DIR = DRIVE_ROOT / 'cache' / 'graphs'
SYNC_DIR = DRIVE_ROOT / 'cache' / 'graphs_sync'
SYNC_DIR.mkdir(parents=True, exist_ok=True)

# --- BUS-BRA images on local disk (same code as Cell 58's helper) ---------
EXTERNAL_LOCAL = Path('/content/workspace/data/external')
if not EXTERNAL_LOCAL.exists() or not any(EXTERNAL_LOCAL.rglob('*.png')):
    EXTERNAL_LOCAL.mkdir(parents=True, exist_ok=True)
    tmp = Path('/content/external.zip')
    shutil.copy(DRIVE_ROOT / 'data' / 'BUSBRA_External.zip', tmp)
    with zipfile.ZipFile(tmp) as zf:
        zf.extractall(EXTERNAL_LOCAL)
    tmp.unlink()
assert len(list(EXTERNAL_LOCAL.rglob('*.png'))) >= 3750, "BUS-BRA images missing"

MERGED_DIR = DRIVE_MANIFESTS / 'merged'
mtr = pd.read_csv(MERGED_DIR / 'train.csv')
mva = pd.read_csv(MERGED_DIR / 'val.csv')
mte = pd.read_csv(MERGED_DIR / 'test.csv')

for p in list(train_df.image_path.head(5)) + list(mtr.image_path.head(5)):
    assert Path(p).exists(), f"Image not on local disk: {p}"


# --- (1) Synchronized cache -------------------------------------------------

def view_seed(key, v):
    return (v * 1_000_003 + zlib.crc32(key.encode())) % (2 ** 31)


def seeded_augment(img, msk, seed):
    """One deterministic draw of train_transform."""
    random.seed(seed)
    np.random.seed(seed)
    if hasattr(train_transform, 'set_random_seed'):
        train_transform.set_random_seed(seed)
    return apply_transform(img, msk, train_transform)


# Development rows needed by E7c (train_df) and by E10 (dev rows of mtr),
# keyed exactly as in the merged index: dev_<sample_id>
dev_rows = {f"dev_{r.sample_id}": r for r in train_df.itertuples()}
for r in mtr[mtr.cohort == 'development'].itertuples():
    key = r.sample_id
    if key not in dev_rows:
        dev_rows[key] = r
bra_rows = {r.sample_id: r for r in mtr[mtr.cohort == 'bus_bra'].itertuples()}


def load_dev(row):
    return load_pair(row)                     # binarized mask, as in Cell 24


def load_bra(row):                            # as in Cell 58
    img = np.array(Image.open(row.image_path).convert('L'))
    msk = np.array(Image.open(row.mask_path).convert('L'))
    if msk.shape != img.shape:
        msk = np.array(Image.fromarray(msk).resize(
            (img.shape[1], img.shape[0]), Image.NEAREST))
    return img, msk


print("=" * 78)
print("SYNCHRONIZED CACHE")
print("=" * 78)
print(f"  Development images       : {len(dev_rows)}")
print(f"  BUS-BRA training images  : {len(bra_rows)}")
print(f"  Variants                 : {VARIANTS_AUG} (variant 0 reused)")
print(f"  Cache folder             : {SYNC_DIR}")
print("=" * 78)

for source, rows, loader_fn in [('dev', dev_rows, load_dev),
                                ('bra', bra_rows, load_bra)]:
    for v in VARIANTS_AUG:
        out = SYNC_DIR / f'sync_{source}_v{v}.pt'
        if out.exists():
            print(f"  skip  {out.name}")
            continue
        t0, shard = time.time(), {}
        for key, row in tqdm(rows.items(), desc=f"{source} v{v}", leave=False):
            img, msk = loader_fn(row)
            img_a, msk_a = seeded_augment(img, msk, view_seed(key, v))
            sid = key.split('_', 1)[1]                # unprefixed, as in Cells 24/58
            g = build_graph(img_a, msk_a, int(row.label), sid, proposed_node_features)
            shard[key] = {'x': g.x.half(), 'edge_index': g.edge_index.short(),
                          'pos': g.pos, 'overlap': g.overlap, 'y': g.y,
                          'sample_id': g.sample_id,
                          'img': torch.from_numpy(np.ascontiguousarray(img_a))}
        torch.save(shard, out)
        print(f"  built {out.name:<22} {len(shard):>5} graphs  "
              f"{out.stat().st_size / 1e6:>6.0f} MB  {(time.time() - t0) / 60:>5.1f} min")

# Determinism check: rebuilding one view must reproduce the stored image
k0 = next(iter(dev_rows))
chk = torch.load(SYNC_DIR / 'sync_dev_v1.pt', weights_only=False)[k0]['img'].numpy()
img, msk = load_dev(dev_rows[k0])
again, _ = seeded_augment(img, msk, view_seed(k0, 1))
print(f"\n  Seeded augmentation reproducible: {bool((again == chk).all())}")

SYNC = {v: {} for v in VARIANTS_AUG}
for v in VARIANTS_AUG:
    for source in ['dev', 'bra']:
        SYNC[v].update(torch.load(SYNC_DIR / f'sync_{source}_v{v}.pt',
                                  weights_only=False))


# --- (2) Datasets that serve the same view to both branches ----------------

def to_cnn_tensor(img_uint8):
    x = img_uint8.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=-1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def to_geo(g, image_t, sample_id):
    overlap = g['overlap']
    node_y = torch.full((len(overlap),), 2, dtype=torch.long)       # normal
    node_y[overlap > NODE_LESION_THRESHOLD] = int(g['y'].item())      # 0/1
    d = GeoData(x=g['x'].float(), edge_index=g['edge_index'].long(),
                pos=g['pos'], overlap=overlap, node_y=node_y, y=g['y'],
                sample_id=sample_id)
    d.image = image_t
    return d


class SyncDataset(torch.utils.data.Dataset):
    """rows: DataFrame with sample_id/image_path/mask_path.
    v0_index: key -> unaugmented cached graph (original cache).
    key_fn: row -> key into v0_index and SYNC."""

    def __init__(self, rows, v0_index, key_fn, training):
        self.rows = rows.reset_index(drop=True)
        self.v0, self.key_fn, self.training = v0_index, key_fn, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        key = self.key_fn(row)
        v = int(np.random.choice(N_TRAIN_VARIANTS)) if self.training else 0
        if v == 0:
            g = self.v0[key]
            img = np.array(Image.open(row.image_path).convert('L'))
            msk = np.array(Image.open(row.mask_path).convert('L'))
            if msk.shape != img.shape:
                msk = np.array(Image.fromarray(msk).resize(
                    (img.shape[1], img.shape[0]), Image.NEAREST))
            img_a, _ = apply_transform(img, msk, eval_transform)  # deterministic
        else:
            g = SYNC[v][key]
            img_a = g['img'].numpy()
        # sample_id as in the original runs: unprefixed for E7c (train_df),
        # prefixed dev_/bra_ for E10 (merged manifest)
        return to_geo(g, to_cnn_tensor(img_a), row.sample_id)


def load_v0(split, prefix):
    return {f"{prefix}{g['sample_id']}": g for g in
            torch.load(CACHE_DIR / f'{split}_proposed_v0.pt', weights_only=False)}


DEV_V0 = {}
for s in ['train', 'val', 'test']:
    DEV_V0.update(load_v0(s, 'dev_'))
BRA_V0 = {f"bra_{g['sample_id']}": g for g in
          torch.load(CACHE_DIR / 'external_proposed_v0.pt', weights_only=False)}
ALL_V0 = {**DEV_V0, **BRA_V0}


def loaders_e7c(seed, bs=16):
    key = lambda r: f"dev_{r.sample_id}"
    gen = torch.Generator(); gen.manual_seed(seed)
    return (GeoDataLoader(SyncDataset(train_df, DEV_V0, key, True), batch_size=bs,
                          shuffle=True, num_workers=0, generator=gen),
            GeoDataLoader(SyncDataset(val_df, DEV_V0, key, False), batch_size=bs,
                          shuffle=False, num_workers=0),
            GeoDataLoader(SyncDataset(test_df, DEV_V0, key, False), batch_size=bs,
                          shuffle=False, num_workers=0))


def loaders_e10(seed, bs=16):
    key = lambda r: r.sample_id
    gen = torch.Generator(); gen.manual_seed(seed)
    return (GeoDataLoader(SyncDataset(mtr, ALL_V0, key, True), batch_size=bs,
                          shuffle=True, num_workers=0, generator=gen),
            GeoDataLoader(SyncDataset(mva, ALL_V0, key, False), batch_size=bs,
                          shuffle=False, num_workers=0),
            GeoDataLoader(SyncDataset(mte, ALL_V0, key, False), batch_size=bs,
                          shuffle=False, num_workers=0))


# --- (3) Training: same loop as Cells 35 and 59 ----------------------------

ALIGN_EPS = 0.05


def alignment_loss(saliency, overlap, batch_vec, num_graphs, eps=ALIGN_EPS):
    """KL(m || a) per graph, averaged over the batch (Cell 31, verbatim)."""
    total, counted = saliency.new_zeros(()), 0
    for g in range(num_graphs):
        sel = batch_vec == g
        s, m = saliency[sel], overlap[sel]
        if m.sum() <= 0:
            continue
        n = s.numel()
        a = torch.softmax(s, dim=0).clamp_min(1e-8)
        m = m / m.sum()
        m = ((1 - eps) * m + eps / n).clamp_min(1e-8)
        total = total + (m * (m.log() - a.log())).sum()
        counted += 1
    return total / max(counted, 1)


@torch.no_grad()
def evaluate_fusion(model, loader):
    model.eval()
    probs, targets, sids = [], [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch.x, batch.edge_index, batch.batch, batch.image)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        targets.append(batch.y.cpu().numpy())
        sids.extend(batch.sample_id)
    y_prob, y_true = np.concatenate(probs), np.concatenate(targets)
    return (compute_metrics(y_true, y_prob),
            pd.DataFrame({'sample_id': sids, 'y_true': y_true, 'y_prob': y_prob}))


def config_from(orig_exp, new_exp):
    """Copy the original run's configuration; only the experiment ID changes."""
    orig = json.loads((RUNS / f'{orig_exp}_seed42' / 'config.json').read_text())
    cfg = {k: v for k, v in orig.items()
           if k not in ('seed', 'run_id', 'created')}
    cfg['exp_id'] = new_exp
    cfg['description'] = f"{orig_exp} with synchronized graph/CNN views (Cell 70)"
    for s in SEEDS[1:]:                       # all seeds used one config
        o = json.loads((RUNS / f'{orig_exp}_seed{s}' / 'config.json').read_text())
        diff = {k for k in cfg if k not in ('exp_id', 'description')
                and o.get(k) != cfg[k]}
        assert not diff, f"{orig_exp} seed {s} config differs in {diff}"
    return cfg


def train_sync(cfg, seed, loaders, weights):
    set_seed(seed)
    run_dir, run_id = make_run_dir(cfg, seed)
    tr, va, te = loaders(seed, cfg['batch_size'])
    model = MSAGraphNet(MULTISCALE_DIM, hidden=tuple(cfg['gat_hidden']),
                        dropout=cfg.get('dropout', 0.3),
                        cnn_dim=cfg.get('cnn_dim', 256)).to(DEVICE)
    cnn_params, graph_params = [], []
    for name, p in model.named_parameters():
        (cnn_params if name.startswith('cnn.') else graph_params).append(p)
    optimizer = torch.optim.AdamW([{'params': cnn_params, 'lr': cfg['cnn_lr']},
                                   {'params': graph_params, 'lr': cfg['lr']}],
                                  weight_decay=cfg['weight_decay'])
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(DEVICE))

    def lr_lambda(epoch):
        if epoch < cfg['warmup_epochs']:
            return (epoch + 1) / cfg['warmup_epochs']
        progress = (epoch - cfg['warmup_epochs']) / max(
            1, cfg['epochs'] - cfg['warmup_epochs'])
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [lr_lambda, lr_lambda])
    lam, freeze_until = cfg['lambda_align'], cfg.get('freeze_cnn_epochs', 0)
    history, best_score, best_epoch, patience = [], -np.inf, -1, 0
    t0 = time.time()

    for epoch in range(cfg['epochs']):
        freeze = epoch < freeze_until
        for p in cnn_params:
            p.requires_grad = not freeze
        model.train()
        if freeze:
            model.cnn.eval()
        for batch in tr:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            logits, sal = model(batch.x, batch.edge_index, batch.batch,
                                batch.image, need_saliency=True)
            loss = criterion(logits, batch.y)
            if lam > 0:
                loss = loss + lam * alignment_loss(sal, batch.overlap,
                                                   batch.batch, batch.num_graphs)
            loss.backward()
            optimizer.step()
        scheduler.step()
        vm, _ = evaluate_fusion(model, va)
        history.append({'epoch': epoch, **{f'val_{k}': v for k, v in vm.items()}})
        if vm['auroc'] > best_score:
            best_score, best_epoch, patience = vm['auroc'], epoch, 0
            torch.save(model.state_dict(), run_dir / 'best.pt')
        else:
            patience += 1
        if not freeze and patience >= cfg['early_stop_patience']:
            break

    model.load_state_dict(torch.load(run_dir / 'best.pt'))
    vm, val_preds = evaluate_fusion(model, va)
    tm, test_preds = evaluate_fusion(model, te)
    pd.DataFrame(history).to_csv(run_dir / 'history.csv', index=False)
    val_preds.to_csv(run_dir / 'predictions_val.csv', index=False)
    test_preds.to_csv(run_dir / 'predictions_test.csv', index=False)
    (run_dir / 'metrics.json').write_text(json.dumps({
        'run_id': run_id, 'seed': seed, 'best_epoch': best_epoch,
        'epochs_run': len(history), 'elapsed_sec': round(time.time() - t0, 1),
        'val': vm, 'test': tm}, indent=2))
    return vm, tm, best_epoch, time.time() - t0


counts = mtr.label.value_counts().sort_index()
merged_weights = torch.tensor((len(mtr) / (2.0 * counts.values)).astype(np.float32))

JOBS = [('E7c', 'E7c_sync', loaders_e7c, class_weights),
        ('E10_merged', 'E10_sync', loaders_e10, merged_weights)]

for orig_exp, new_exp, loaders, weights in JOBS:
    cfg = config_from(orig_exp, new_exp)
    print("\n" + "=" * 78)
    print(f"{new_exp}  (configuration copied from {orig_exp})")
    print("=" * 78)
    for seed in SEEDS:
        if (RUNS / f'{new_exp}_seed{seed}' / 'metrics.json').exists():
            print(f"  seed {seed}: done, skipped")
            continue
        vm, tm, be, el = train_sync(cfg, seed, loaders, weights)
        print(f"  seed {seed}: val {vm['auroc']:.4f}  test {tm['auroc']:.4f}  "
              f"(best epoch {be}, {el / 60:.1f} min)")


# --- (4) Summary: original vs synchronized, same splits --------------------

def summary(exp):
    vals = [json.loads((RUNS / f'{exp}_seed{s}' / 'metrics.json').read_text())
            for s in SEEDS]
    t = np.array([m['test']['auroc'] for m in vals])
    fv = [pd.read_csv(RUNS / f'{exp}_seed{s}' / 'predictions_val.csv')
          .set_index('sample_id').sort_index() for s in SEEDS]
    ft = [pd.read_csv(RUNS / f'{exp}_seed{s}' / 'predictions_test.csv')
          .set_index('sample_id').sort_index() for s in SEEDS]
    pv = pd.concat([f.y_prob for f in fv], axis=1).mean(axis=1)
    pt = pd.concat([f.y_prob for f in ft], axis=1).mean(axis=1)
    thr = select_threshold(fv[0].y_true.values, pv.values)
    thr = float(thr[0]) if isinstance(thr, tuple) else float(thr)
    ens = compute_metrics(ft[0].y_true.values, pt.values, thr)
    return t.mean(), t.std(ddof=1), ens, thr


rows = []
for orig_exp, new_exp, _, _ in JOBS:
    for exp in (orig_exp, new_exp):
        m, sd, ens, thr = summary(exp)
        rows.append({'experiment': exp, 'test_auroc_mean': m, 'test_auroc_sd_ddof1': sd,
                     'ens_auroc': ens['auroc'], 'ens_accuracy': ens['accuracy'],
                     'ens_sensitivity': ens['sensitivity'],
                     'ens_specificity': ens['specificity'], 'threshold': thr})
res = pd.DataFrame(rows)
res.to_csv(DRIVE_RESULTS / 'sync_retraining_summary.csv', index=False)
pd.set_option('display.width', 160)
print("\n" + "=" * 78)
print("ORIGINAL vs SYNCHRONIZED  (internal test; E7c n=215, E10 n=489)")
print("=" * 78)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\n  Saved to Drive: results/sync_retraining_summary.csv")
