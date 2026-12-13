"""
DAiSEE Data Shape Audit — READ-ONLY, no data modification.
"""
import json, numpy as np
from pathlib import Path
from collections import defaultdict, Counter

MANIFEST = Path('splits/daisee_manifest.json')
SCALER   = Path('scalers/daisee_scaler.json')
RAW_DIR  = Path('data/processed/daisee')

# -------------------------------------------------------
# 1. Load manifest
# -------------------------------------------------------
with open(MANIFEST) as f:
    manifest = json.load(f)

ok_items = [x for x in manifest if x.get('status') in ('ok','cached')]
print(f"Total manifest entries : {len(manifest)}")
print(f"Usable (ok/cached)     : {len(ok_items)}")

# -------------------------------------------------------
# 2. Split counts + participant disjointness
# -------------------------------------------------------
splits = defaultdict(list)
for x in ok_items:
    splits[x['split']].append(x)

p_sets = {}
for sp, items in splits.items():
    participants = set(x['clip_id'][:6] for x in items)
    p_sets[sp] = participants
    print(f"  [{sp}] {len(items)} clips | {len(participants)} unique participants")

p_train = p_sets.get('train', set())
p_val   = p_sets.get('validation', set())
p_test  = p_sets.get('test', set())
print(f"  Train+Val  overlap : {len(p_train & p_val)} participants")
print(f"  Train+Test overlap : {len(p_train & p_test)} participants")
print(f"  Val+Test   overlap : {len(p_val   & p_test)} participants")

# -------------------------------------------------------
# 3. Label distribution
# -------------------------------------------------------
print()
for sp, items in splits.items():
    dist = dict(sorted(Counter(x['label'] for x in items).items()))
    print(f"  [{sp}] official engagement labels: {dist}")

# -------------------------------------------------------
# 4. Sample NPZ keys + shapes from each split
# -------------------------------------------------------
print()
print("--- NPZ KEY / SHAPE AUDIT ---")
seen_keys   = defaultdict(set)
seen_shapes = defaultdict(set)
sampled     = 0

for item in ok_items[:30]:
    p = item.get('normalized_npz') or item.get('npz')
    if not p or not Path(p).exists():
        continue
    data = np.load(p)
    for k in data.files:
        seen_keys[item['split']].add(k)
        seen_shapes[item['split']].add((k, data[k].shape))
    sampled += 1

print(f"Sampled {sampled} files from first 30 manifest entries")
for sp in ['train', 'validation', 'test']:
    if sp in seen_keys:
        print(f"  [{sp}] keys   : {sorted(seen_keys[sp])}")
        print(f"  [{sp}] shapes : {sorted(str(s) for s in seen_shapes[sp])}")

# -------------------------------------------------------
# 5. Full pass — detect any multi-dimensional / temporal arrays
# -------------------------------------------------------
print()
print("--- TEMPORAL / MULTI-VECTOR DETECTION (full pass) ---")
has_temporal  = False
extra_keys    = set()

for item in ok_items:
    p = item.get('normalized_npz') or item.get('npz')
    if not p or not Path(p).exists():
        continue
    data = np.load(p)
    for k in data.files:
        if k not in ('features', 'label'):
            extra_keys.add(k)
        if k == 'features':
            feats = data['features']
            if feats.ndim > 1:
                has_temporal = True
                print(f"  MULTI-DIM: {Path(p).name}  shape={feats.shape}")
                break
    if has_temporal:
        break

if not has_temporal:
    print("  RESULT: All 'features' arrays are 1-D (flat vectors). No temporal sequences found.")
if extra_keys:
    print(f"  Extra keys found beyond features/label: {extra_keys}")
else:
    print("  Only keys present: ['features', 'label'] — no hidden temporal arrays.")

# -------------------------------------------------------
# 6. Exact shape of each sample (train / val / test representative)
# -------------------------------------------------------
print()
print("--- EXACT SAMPLE SHAPE PER SPLIT ---")
for sp in ['train', 'validation', 'test']:
    for item in splits[sp]:
        p = item.get('normalized_npz') or item.get('npz')
        if p and Path(p).exists():
            d = np.load(p)
            print(f"  [{sp}] clip_id={item['clip_id']}  features.shape={d['features'].shape}  label={d['label']}  label_dtype={d['label'].dtype}")
            break

# -------------------------------------------------------
# 7. Raw (un-normalized) npz audit
# -------------------------------------------------------
print()
print("--- RAW NPZ AUDIT (data/processed/daisee/train, first 5) ---")
raw_train = list((RAW_DIR / 'train').glob('*.npz'))[:5]
for p in raw_train:
    d = np.load(p)
    info = {k: d[k].shape for k in d.files}
    print(f"  {p.name}: {info}")

# -------------------------------------------------------
# 8. Scaler audit
# -------------------------------------------------------
print()
print("--- SCALER AUDIT ---")
with open(SCALER) as f:
    sc = json.load(f)
print(f"  dataset    : {sc.get('dataset')}")
print(f"  n_features : {sc.get('n_features')}")
print(f"  fitted on  : n_train={sc.get('n_train')}  n_val={sc.get('n_val')}  n_test={sc.get('n_test')}")
print(f"  mean len   : {len(sc['mean'])}")
print(f"  std len    : {len(sc['std'])}")
std_arr = np.array(sc['std'])
print(f"  std min    : {std_arr.min():.6f}")
print(f"  std max    : {std_arr.max():.6f}")
print(f"  zero-std dims : {int((std_arr == 0).sum())}")
