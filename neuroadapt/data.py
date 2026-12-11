from pathlib import Path
import numpy as np
import pandas as pd

CHANNELS = [f'{site}_{opt}_{chrom}' for site in ('AB','CD') for opt in ('I','PHI') for chrom in ('O','DO')]
CLASSES = np.arange(4)

def features(x):
    """Fixed per-window features; no fitting across subjects."""
    t = np.linspace(-1, 1, len(x))
    return np.concatenate([x.mean(0), x.std(0), t @ x / (t @ t), np.mean(np.abs(np.diff(x, axis=0)), axis=0)])

def load(root):
    rows = []
    for path in sorted(Path(root).rglob('*.csv')):
        df = pd.read_csv(path)
        if not set(['chunk','label',*CHANNELS]).issubset(df.columns):
            continue
        for chunk, g in df.groupby('chunk', sort=True):
            if g.label.nunique() != 1:
                raise ValueError(f'Mixed labels: {path}, {chunk}')
            y = g.label.iloc[0]
            if y not in CLASSES: continue
            x = g[CHANNELS].to_numpy(float)
            if len(x) not in (150,156):
                raise ValueError(f'Expected 30-second windows (150/156 rows): {path}, {chunk}, got {len(x)}')
            if not np.isfinite(x).all(): continue
            rows.append((path.stem, int(chunk), int(y), features(x)))
    if not rows: raise ValueError('No compatible CSVs found. Download the Tufts 30-second sliding-window CSVs.')
    groups, chunks, y, X = zip(*rows)
    if len(set(zip(groups,chunks))) != len(rows):
        raise ValueError('Duplicate subject/chunk keys. Use one CSV per participant.')
    return np.stack(X), np.array(y), np.array(groups), np.array(chunks)

def calibration_split(y, chunks, k=2, guard=50):
    """Retrospective labeled calibration; purge potentially overlapping windows."""
    selected = []
    for c in CLASSES:
        candidates = np.flatnonzero(y == c)
        count = 0
        for i in candidates[np.argsort(chunks[candidates])]:
            if all(abs(chunks[i] - chunks[j]) >= guard for j in selected):
                selected.append(i); count += 1
                if count == k: break
        if count != k: raise ValueError(f'Insufficient separated calibration windows for class {c}')
    cal = np.array(selected, dtype=int)
    test = np.flatnonzero(np.all(np.abs(chunks[:,None] - chunks[cal]) >= guard, axis=1))
    if not np.array_equal(np.unique(y[test]), CLASSES):
        raise ValueError('All four classes must survive overlap purge')
    return cal, test

def synthetic(seed=42, n_subjects=6):
    """Artificial signals only; tests software, never scientific performance."""
    rng = np.random.default_rng(seed)
    X=[]; y=[]; groups=[]; chunks=[]
    for s in range(n_subjects):
        offset=rng.normal(0, .4, 8)
        for c in CLASSES:
            for j in range(10):
                x=rng.normal(0, .8, (150,8))+offset+c*.3*np.arange(1,9)/8
                X.append(features(x)); y.append(c); groups.append(f'sim-{s}'); chunks.append((c*10+j)*60)
    return np.array(X),np.array(y),np.array(groups),np.array(chunks)
