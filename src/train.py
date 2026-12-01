"""Run the predeclared comparison, freeze validation choices, then evaluate test."""
import json
import hashlib
import platform
import time
import importlib.metadata
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from src.config import ROOT, FEATURES, NUMERIC, CATEGORICAL, TARGET, SEED, MODEL_VERSION
from src.data_pipeline import load_data, split_data, data_audit, sha256
from src.evaluate import choose_threshold, metrics, group_bootstrap_ap
from src.monitor import reference_edges


def preprocessing(scale=True):
    numeric=[('imputer',SimpleImputer(strategy='median'))]
    if scale:
        numeric.append(('scale',StandardScaler()))
    return ColumnTransformer([
        ('numeric',Pipeline(numeric),NUMERIC),
        ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
          ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL),
    ],remainder='drop',verbose_feature_names_out=True)


def candidates():
    return {
      'dummy_prior':Pipeline([('preprocess',preprocessing()),('model',DummyClassifier(strategy='prior'))]),
      'weighted_logistic':Pipeline([('preprocess',preprocessing()),('model',LogisticRegression(
          C=1.0,class_weight='balanced',max_iter=2000,random_state=SEED))]),
      **{f'weighted_hgb_leaves_{leaf}':Pipeline([('preprocess',preprocessing(scale=False)),
          ('model',HistGradientBoostingClassifier(max_iter=150,learning_rate=.06,max_leaf_nodes=leaf,
              min_samples_leaf=30,l2_regularization=1.,class_weight='balanced',
              early_stopping=False,random_state=SEED))]) for leaf in [15,31]},
    }


def training_configuration(models, train, dataset_sha256):
    """Canonical fit configuration, captured before any held-out test scoring."""
    configuration = {
        'dataset_sha256': dataset_sha256,
        'training_record_ids_sha256': hashlib.sha256(
            ','.join(str(int(v)) for v in train['ID']).encode()
        ).hexdigest(),
        'seed': SEED,
        'feature_names': FEATURES,
        'numeric_features': NUMERIC,
        'categorical_features': CATEGORICAL,
        'numeric_imputation': 'training median',
        'categorical_imputation': 'training mode',
        'categorical_encoding': 'training-fitted one-hot; unknown ignored',
        'scaling': 'training StandardScaler for dummy/logistic; none for HGB',
        'model_parameters': {
            name: pipe.named_steps['model'].get_params()
            for name, pipe in models.items()
        },
    }
    canonical = json.dumps(configuration, sort_keys=True, separators=(',', ':'))
    return {'fit_configuration': configuration,
            'fit_configuration_sha256': hashlib.sha256(canonical.encode()).hexdigest()}


def reference_statistics(frame):
    reference={}
    for col in FEATURES:
        values=frame[col].to_numpy(dtype=float)
        if col in CATEGORICAL:
            categories,counts=np.unique(values,return_counts=True)
            reference[col]={'kind':'categorical','categories':categories.tolist(),
                            'counts':counts.tolist(),'n':len(values),'missing_rate':0.0}
        else:
            # Persist the same tie-aware bins used by the monitoring CLI.
            edges=reference_edges(values)
            counts=np.histogram(values,bins=edges)[0]
            reference[col]={'kind':'numeric','bin_edges':[None if not np.isfinite(v) else float(v) for v in edges],
                            'counts':counts.tolist(),'n':len(values),'missing_rate':0.0}
    return reference


def main():
    for sub in ['artifacts','results','data']:
        (ROOT/sub).mkdir(exist_ok=True)
    frame=load_data(); parts,manifest=split_data(frame)
    train,val,test=(parts[k] for k in ['train','validation','test'])
    audit=data_audit(frame,parts,manifest)
    all_models=candidates(); validation={}; fit_times={}; thresholds={}; val_scores={}
    # No test arrays are scored inside the selection loop.
    with threadpool_limits(limits=1):
        for name,pipe in all_models.items():
            start=time.perf_counter(); pipe.fit(train[FEATURES],train[TARGET])
            fit_times[name]=time.perf_counter()-start
            score=pipe.predict_proba(val[FEATURES])[:,1]; val_scores[name]=score
            thresholds[name]=choose_threshold(val[TARGET],score,fn_cost=5)
            validation[name]=metrics(val[TARGET],score,thresholds[name])
            print(name,'validation AP',round(validation[name]['average_precision'],5),'fit_s',round(fit_times[name],2),flush=True)
        # Primary criterion is ranking quality (AP), not minimum validation cost.
        selected=max(all_models,key=lambda name:validation[name]['average_precision'])
        threshold=thresholds[selected]
        cost_thresholds={str(ratio):choose_threshold(val[TARGET],val_scores[selected],ratio) for ratio in [1,5,10]}
        selection={'selected_model':selected,'primary_selection_metric':'validation average precision',
            'threshold_policy':'validation FP + 5 FN; score >= threshold; ties use greatest threshold',
            'threshold':threshold,'candidate_names':list(all_models),'thresholds':thresholds,
            'cost_sensitivity_thresholds':cost_thresholds,'test_used_for_selection':False,
            **training_configuration(all_models,train,audit['dataset_sha256'])}
        (ROOT/'results'/'training_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
        # Selection is now frozen, persisted and never changed using the test results.
        test_metrics={}; scores_test={}; pr_curves={}
        for name,pipe in all_models.items():
            score=pipe.predict_proba(test[FEATURES])[:,1]; scores_test[name]=score
            test_metrics[name]=metrics(test[TARGET],score,thresholds[name])
            precision,recall,pr_thresholds=precision_recall_curve(test[TARGET],score)
            pr_curves[name]={'precision':precision.tolist(),'recall':recall.tolist(),'thresholds':pr_thresholds.tolist()}
        selected_scores=scores_test[selected]
        sensitivity={ratio:metrics(test[TARGET],selected_scores,t,float(ratio)) for ratio,t in cost_thresholds.items()}
        groups=manifest.loc[manifest['split']=='test','feature_group'].to_numpy()
        ci=group_bootstrap_ap(test[TARGET],selected_scores,groups)
    training_ranges={col:{'min':float(train[col].min()),'max':float(train[col].max())} for col in FEATURES}
    reference=reference_statistics(train)
    bundle={'pipeline':all_models[selected],'feature_names':FEATURES,'threshold':threshold,
            'model_version':MODEL_VERSION,'reference':reference,'training_ranges':training_ranges}
    artifact=ROOT/'artifacts'/'model.joblib'; joblib.dump(bundle,artifact,compress=3)
    versions={package:importlib.metadata.version(package) for package in ['numpy','pandas','scikit-learn','scipy','joblib','xlrd','threadpoolctl']}
    metadata={**selection,'model_version':MODEL_VERSION,'feature_names':FEATURES,
        'seed':SEED,'python':platform.python_version(),'versions':versions,
        'dataset_sha256':audit['dataset_sha256'],'artifact_sha256':sha256(artifact),
        'training_ranges':training_ranges,'reference':reference,
        'trained_on_rows':len(train),'training_threads':1,
        'score_semantics':'Uncalibrated class-weighted risk score, not a calibrated probability.',
        'parameters':{name:{k:v for k,v in pipe.named_steps['model'].get_params().items()} for name,pipe in all_models.items()}}
    (ROOT/'artifacts'/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Store fitted training statistics to make fitting provenance inspectable.
    prep=all_models[selected].named_steps['preprocess']
    audit['fitted_numeric_medians']=dict(zip(NUMERIC,prep.named_transformers_['numeric'].named_steps['imputer'].statistics_.tolist()))
    audit['fitted_categorical_modes']=dict(zip(CATEGORICAL,prep.named_transformers_['categorical'].named_steps['imputer'].statistics_.tolist()))
    audit['fitted_categories']={col:values.tolist() for col,values in zip(CATEGORICAL,prep.named_transformers_['categorical'].named_steps['encoder'].categories_)}
    audit['training_numeric_medians_match']=bool(np.allclose(train[NUMERIC].median(),prep.named_transformers_['numeric'].named_steps['imputer'].statistics_))
    report={'audit':audit,'selection':selection,'validation':validation,'test':test_metrics,
        'fit_seconds':fit_times,'cost_sensitivity':sensitivity,'selected_model_ap_ci':ci,
        'test_naive_policies':{'flag_none_cost_5':int(5*test[TARGET].sum()),
                             'flag_all_cost_5':int((1-test[TARGET]).sum())},
        'versions':versions,'python':platform.python_version()}
    (ROOT/'results'/'training_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    (ROOT/'results'/'training_pr_curves.json').write_text(json.dumps(pr_curves)+'\n')
    predictions=pd.DataFrame({'record_id':test['ID'],'feature_group':groups,'target':test[TARGET],**scores_test})
    predictions.to_csv(ROOT/'results'/'training_test_predictions.csv',index=False)
    example={'record_id':'example-001','features':{col:float(test.iloc[0][col]) if col in NUMERIC else int(test.iloc[0][col]) for col in FEATURES}}
    (ROOT/'data'/'example_request.json').write_text(json.dumps(example,indent=2)+'\n')
    print(json.dumps({'selected':selected,'threshold':threshold,'test':test_metrics[selected],'ci':ci,'splits':audit['splits']},indent=2))


if __name__=='__main__':
    main()
