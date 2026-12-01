"""Threshold policy, independent evaluation and cluster bootstrap uncertainty."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_score, recall_score, confusion_matrix, brier_score_loss)


def choose_threshold(y, scores, fn_cost=5.0):
    """Minimize FP+fn_cost*FN. Ties choose the largest threshold (fewer flags)."""
    y=np.asarray(y,dtype=int); scores=np.asarray(scores,dtype=float)
    order=np.argsort(-scores, kind='stable'); s=scores[order]; t=y[order]
    ends=np.r_[np.flatnonzero(s[:-1] != s[1:]),len(s)-1]
    tp=np.cumsum(t)[ends]; fp=ends+1-tp; fn=y.sum()-tp
    thresholds=np.r_[np.nextafter(s.max(),np.inf),s[ends]]
    costs=np.r_[fn_cost*y.sum(),fp+fn_cost*fn]
    best=int(np.argmin(costs)) # Descending thresholds makes tie-break explicit.
    return float(thresholds[best])


def metrics(y, scores, threshold, fn_cost=5.0):
    y=np.asarray(y,dtype=int); scores=np.asarray(scores,dtype=float)
    predicted=scores >= threshold
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return {'n':len(y), 'positives':int(y.sum()), 'prevalence':float(y.mean()),
            'average_precision':float(average_precision_score(y,scores)),
            'roc_auc':float(roc_auc_score(y,scores)),
            'f1_macro':float(f1_score(y,predicted,average='macro')),
            'precision':float(precision_score(y,predicted,zero_division=0)),
            'recall':float(recall_score(y,predicted,zero_division=0)),
            'brier_uncalibrated':float(brier_score_loss(y,scores)),
            'threshold':float(threshold), 'flag_rate':float(predicted.mean()),
            'confusion_matrix':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
            'cost_fp_plus_fn_weight':float(fp+fn_cost*fn),
            'cost_per_1000':float(1000*(fp+fn_cost*fn)/len(y)), 'fn_cost':fn_cost}


def group_bootstrap_ap(y, scores, groups, repetitions=400, seed=42):
    """Resample predictor groups, preserving all rows of each sampled group."""
    y=np.asarray(y); scores=np.asarray(scores); groups=np.asarray(groups)
    unique,inverse=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(seed); aps=[]
    for _ in range(repetitions):
        multiplicity=np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique))
        weights=multiplicity[inverse]
        if (weights[y==1].sum() == 0) or (weights[y==0].sum() == 0):
            continue
        aps.append(average_precision_score(y,scores,sample_weight=weights))
    lo,hi=np.quantile(aps,[.025,.975])
    return {'metric':'average_precision','method':'percentile bootstrap of predictor-profile groups',
            'repetitions':len(aps),'seed':seed,'lower_95':float(lo),'upper_95':float(hi),
            'interpretation':'Conditional on the fitted model and fixed test partition; not training-process uncertainty.'}
