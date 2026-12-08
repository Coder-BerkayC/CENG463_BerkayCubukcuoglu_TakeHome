"""Training-only GaussianNB assumption diagnostics; no estimator fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import shapiro, skew

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05
CORR_THRESHOLD = 0.8


def diagnose(frame):
    features = frame.drop(columns=['source_row_id', 'class'])
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite training predictors')
    rows, pairs, summary = [], [], {}
    for label, group in frame.groupby('class', sort=True):
        x = group[features.columns]
        for feature in x:
            z = x[feature].to_numpy(dtype=float)
            constant = np.unique(z).size == 1
            w, p = (None, None) if constant else map(float, shapiro(z))
            rows.append(dict(label=label, feature=feature, n=len(z), unique=int(np.unique(z).size), zero_fraction=float(np.mean(z == 0)), mean=float(z.mean()), std=float(z.std(ddof=0)), skewness=None if constant else float(skew(z, bias=False)), shapiro_w=w, shapiro_p=p))
        subset = [r for r in rows if r['label'] == label]
        tested = [r for r in subset if r['shapiro_p'] is not None]
        for r in subset:
            p = r['shapiro_p']
            r['bonferroni_p'] = None if p is None else min(1.0, p * len(tested))
        nonconstant = x.loc[:, x.nunique() > 1]
        for method in ('pearson', 'spearman'):
            corr = nonconstant.corr(method=method)
            for i, a in enumerate(corr.columns):
                for b in corr.columns[i+1:]:
                    pairs.append(dict(label=label, method=method, feature_a=a, feature_b=b, correlation=float(corr.loc[a,b])))
        counts = {}
        for method in ('pearson', 'spearman'):
            cp = [p for p in pairs if p['label'] == label and p['method'] == method]
            strong = sorted((p for p in cp if abs(p['correlation']) >= CORR_THRESHOLD), key=lambda p: -abs(p['correlation']))
            counts[method] = {'pairs_tested':len(cp), 'abs_ge_0_8':len(strong), 'top_3':strong[:3]}
        summary[label] = {'n':len(x),'features':len(x.columns),'constant_features':[r['feature'] for r in subset if r['unique'] == 1], 'shapiro_tested':len(tested),'raw_p_lt_0_05':sum(r['shapiro_p'] < ALPHA for r in tested),'bonferroni_p_lt_0_05':sum(r['bonferroni_p'] < ALPHA for r in tested),'correlations':counts}
    return pd.DataFrame(rows), pd.DataFrame(pairs), summary


def main():
    path = ROOT / 'data/prepared/qsar_train.csv'
    manifest = ROOT / 'data/splits/qsar_manifest.csv'
    split = json.loads((ROOT / 'results/split/split_summary.json').read_text())['datasets']['qsar']
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != split['manifest_sha256']:
        raise ValueError('Split manifest changed')
    frame = pd.read_csv(path)
    m = pd.read_csv(manifest)
    ids = set(m.loc[m.partition == 'train','source_row_id'])
    if not frame.source_row_id.is_unique or set(frame.source_row_id) != ids or len(frame) != split['sizes']['train']:
        raise ValueError('Training rows do not match frozen manifest')
    if frame['class'].value_counts().to_dict() != {'NRB':488, 'RB':248} or frame.shape[1] != 43:
        raise ValueError('Unexpected training schema or counts')
    rows,pairs,by_class = diagnose(frame)
    result = {'scope':'QSAR fixed training only','manifest_sha256':digest,'train_rows':len(frame),'alpha':ALPHA,'bonferroni_scope':'nonconstant features within class','absolute_correlation_threshold':CORR_THRESHOLD,'model_fits':0,'by_class':by_class}
    out = ROOT / 'results/assumptions'
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / 'gaussian_nb_features.csv', index=False)
    pairs.to_csv(out / 'gaussian_nb_correlations.csv', index=False)
    (out / 'gaussian_nb_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
