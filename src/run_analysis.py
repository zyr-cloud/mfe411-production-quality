"""Reproducible binary-outcome study. Restricted data stay outside this repository."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix, brier_score_loss,
    precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED = 411

def models():
    """Small, fixed model set; tune neither settings nor selection on the test set."""
    return {
        'Prior baseline': DummyClassifier(strategy='prior'),
        'Logistic regression': make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(),
            StandardScaler(), LogisticRegression(C=1, max_iter=3000, random_state=SEED)),
        'Random forest': make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(),
            RandomForestClassifier(n_estimators=250, min_samples_leaf=5,
                max_features='sqrt', class_weight='balanced_subsample', random_state=SEED, n_jobs=1)),
        'Histogram boosting': make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(),
            HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                learning_rate=0.05, l2_regularization=2, early_stopping=False, random_state=SEED))}

def scores(y, p, threshold=0.5):
    """Ranking, threshold and calibration metrics; Y=1 is the statistical positive class."""
    z = p >= threshold
    return dict(ap=float(average_precision_score(y,p)), auc=float(roc_auc_score(y,p)),
        balanced_accuracy=float(balanced_accuracy_score(y,z)), precision=float(precision_score(y,z,zero_division=0)),
        recall=float(recall_score(y,z,zero_division=0)), f1=float(f1_score(y,z,zero_division=0)),
        brier=float(brier_score_loss(y,p)), threshold=float(threshold),
        confusion=confusion_matrix(y,z,labels=[0,1]).tolist())

def bootstrap(y,p,groups,baseline,repeats=1000):
    """Resample whole feature groups, preserving within-group dependence."""
    rng=np.random.default_rng(SEED)
    ids=np.unique(groups)
    lookup={g:np.flatnonzero(groups==g) for g in ids}
    vals=[]
    for _ in range(repeats):
        ix=np.concatenate([lookup[g] for g in rng.choice(ids,len(ids),replace=True)])
        if len(np.unique(y[ix]))<2:
            continue
        ap=average_precision_score(y[ix],p[ix])
        vals.append([ap,roc_auc_score(y[ix],p[ix]),ap-average_precision_score(y[ix],baseline[ix])])
    return {k:np.quantile(np.asarray(vals)[:,j],[.025,.975]).tolist()
        for j,k in enumerate(['ap','auc','ap_difference_vs_logistic'])}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('outputs'))
    args=parser.parse_args()
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(args.data)
    if 'Y' not in frame or set(frame.Y.unique())!={0,1}:
        raise ValueError('Input must contain binary Y coded 0 and 1.')
    X=frame.drop(columns='Y'); y=frame.Y
    if not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes):
        raise ValueError('All input features must be numeric.')
    if np.isinf(X.to_numpy()).any():
        raise ValueError('Infinite feature values require an explicit data-quality decision.')
    # Factorization uses feature values only: identical inputs never cross partitions.
    groups=pd.factorize(pd.MultiIndex.from_frame(X))[0]
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    train,test=next(outer.split(X,y,groups))
    assert not set(groups[train]) & set(groups[test])
    Xt,yt,gt=X.iloc[train],y.iloc[train],groups[train]
    Xe,ye,ge=X.iloc[test],y.iloc[test],groups[test]
    cv=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+1).split(Xt,yt,gt))
    for a,b in cv:
        assert not set(gt[a]) & set(gt[b])
    audit={'rows':len(frame),'features':X.shape[1],'unique_feature_groups':len(np.unique(groups)),
        'exact_duplicate_rows':int(frame.duplicated().sum()),
        'conflicting_feature_groups':int((frame.assign(group=groups).groupby('group').Y.nunique()>1).sum()),
        'missing_cells':int(frame.isna().sum().sum()),'constant_features':X.columns[X.nunique()==1].tolist(),
        'class_counts':y.value_counts().sort_index().to_dict(),
        'train_rows':len(train),'test_rows':len(test),'train_groups':len(np.unique(gt)),
        'test_groups':len(np.unique(ge)),'train_positive_rate':float(yt.mean()),'test_positive_rate':float(ye.mean()),
        'sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'seed':SEED}
    # Row identifiers are restricted local artefacts; never commit outputs.
    pd.DataFrame({'source_row':np.arange(len(frame)),'feature_group':groups,
        'partition':np.where(np.isin(np.arange(len(frame)),test),'test','development')}).to_csv(out/'split_manifest.csv',index=False)
    X.describe().T.assign(missing=X.isna().sum(),unique=X.nunique()).to_csv(out/'feature_audit.csv')
    candidates=models(); cv_rows=[]
    scoring={'ap':'average_precision','auc':'roc_auc','balanced_accuracy':'balanced_accuracy'}
    for name,model in candidates.items():
        r=cross_validate(model,Xt,yt,cv=cv,scoring=scoring,n_jobs=1)
        cv_rows.append({'model':name,**{f'{k}_mean':float(r['test_'+k].mean()) for k in scoring},
            **{f'{k}_std':float(r['test_'+k].std(ddof=1)) for k in scoring}})
        print('CV',name,cv_rows[-1],flush=True)
    cdf=pd.DataFrame(cv_rows); cdf.to_csv(out/'cross_validation.csv',index=False)
    winner=cdf.sort_values('ap_mean',ascending=False).iloc[0]['model']
    chosen=clone(candidates[winner])
    oof=cross_val_predict(chosen,Xt,yt,cv=cv,method='predict_proba',n_jobs=1)[:,1]
    grid=np.linspace(.05,.95,181)
    f=np.array([f1_score(yt,oof>=t) for t in grid])
    threshold=float(grid[np.argmax(f)])
    fitted={}; predictions={}; result_rows=[]
    for name,model in candidates.items():
        start=time.perf_counter(); model.fit(Xt,yt); seconds=time.perf_counter()-start
        p=model.predict_proba(Xe)[:,1]; fitted[name]=model; predictions[name]=p
        result_rows.append({'model':name,**scores(ye,p),'fit_seconds':seconds})
    chosen=fitted[winner]; p=predictions[winner]
    selected=scores(ye,p,threshold)
    ci=bootstrap(ye.to_numpy(),p,ge,predictions['Logistic regression'])
    # Deduplicated scoring is a sensitivity analysis, not an alternative selected test split.
    unique=np.unique(ge,return_index=True)[1]
    dedup=scores(ye.to_numpy()[unique],p[unique],threshold)
    # Predefined ablation: all grinding-disc use counters, fitted only on development data.
    wear=[c for c in X if ('use times' in c.lower() or 'times of using' in c.lower())]
    reduced=clone(candidates[winner]); reduced.fit(Xt.drop(columns=wear),yt)
    ablation=scores(ye,reduced.predict_proba(Xe.drop(columns=wear))[:,1])
    importance=permutation_importance(chosen,Xe,ye,scoring='average_precision',n_repeats=20,random_state=SEED,n_jobs=1)
    imp=pd.DataFrame({'feature':X.columns,'ap_decrease':importance.importances_mean,
        'shuffle_std':importance.importances_std}).sort_values('ap_decrease',ascending=False)
    imp.to_csv(out/'permutation_importance.csv',index=False)
    # Ordered-file stress test is not called temporal validation: timestamp semantics are unknown.
    boundary=int(len(frame)*.8); late=np.arange(boundary,len(frame)); early=np.arange(boundary)
    early=early[~np.isin(groups[early],groups[late])]
    stress=clone(candidates[winner]); stress.fit(X.iloc[early],y.iloc[early])
    stress_scores=scores(y.iloc[late],stress.predict_proba(X.iloc[late])[:,1],0.5)
    stress_scores['positive_rate']=float(y.iloc[late].mean())
    stress_scores['development_positive_rate']=float(y.iloc[early].mean())
    # Exploratory diagnostics after the main test; do not select a new production model.
    from sklearn.tree import DecisionTreeClassifier
    tree=DecisionTreeClassifier(max_depth=3,min_samples_leaf=10,random_state=SEED)
    tree.fit(Xt,yt)
    shallow=scores(ye,tree.predict_proba(Xe)[:,1])
    q1,q3=Xt.quantile(.25),Xt.quantile(.75); iqr=q3-q1
    outlier_counts=((Xt<q1-1.5*iqr)|(Xt>q3+1.5*iqr)).sum()
    pd.DataFrame({'iqr_flag_count_development':outlier_counts}).to_csv(out/'outlier_audit.csv')
    # Negative control: shuffle labels at group level to retain duplicate consistency.
    rng=np.random.default_rng(SEED)
    group_labels=pd.DataFrame({'g':gt,'y':yt.to_numpy()}).groupby('g').y.first()
    shuffled=dict(zip(group_labels.index,rng.permutation(group_labels.to_numpy())))
    null_y=np.array([shuffled[g] for g in gt]); null=clone(candidates[winner])
    null.fit(Xt,null_y); null_scores=scores(ye,null.predict_proba(Xe)[:,1])
    summary={'audit':audit,'cv':cv_rows,'test_models':result_rows,'selected_model':winner,
        'selected_threshold':threshold,'oof_f1':float(f.max()),'selected_test':selected,
        'bootstrap_95_percent':ci,'deduplicated_test':dedup,'without_wear_counters':ablation,
        'wear_counter_features':wear,'ordered_file_stress':{'train_rows':len(early),'test_rows':len(late),**stress_scores},
        'shallow_tree_exploratory':shallow,'shuffled_label_negative_control':null_scores,
        'top_features':imp.head(8).to_dict('records'),
        'environment':{'python':platform.python_version(),'sklearn':sklearn.__version__,
            'pandas':pd.__version__,'numpy':np.__version__}}
    (out/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    pd.DataFrame(result_rows).drop(columns='confusion').to_csv(out/'test_metrics.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name,pr in predictions.items():
        precision,recall,_=precision_recall_curve(ye,pr); axs[0].plot(recall,precision,label=name)
        fp,tp,_=roc_curve(ye,pr); axs[1].plot(fp,tp,label=name)
    axs[0].axhline(ye.mean(),color='gray',ls=':'); axs[0].set(xlabel='Recall (Y=1)',ylabel='Precision (Y=1)',title='Held-out precision-recall')
    axs[1].plot([0,1],[0,1],color='gray',ls=':'); axs[1].set(xlabel='False-positive rate',ylabel='True-positive rate',title='Held-out ROC')
    axs[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'performance.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); top=imp.head(8).iloc[::-1]
    ax.barh(top.feature,top.ap_decrease,xerr=top.shuffle_std,color='#267c91')
    ax.set(xlabel='Average-precision decrease (mean +/- shuffle SD)',title='Model reliance on process variables')
    fig.tight_layout(); fig.savefig(out/'importance.png',dpi=220); plt.close(fig)
    fig,ax=plt.subplots(figsize=(4,3.5)); cm=np.array(selected['confusion']); ax.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center',fontsize=18,color='white' if v>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted label',ylabel='Observed label',title=f'{winner}; threshold {threshold:.3f}')
    fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=220); plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    main()
