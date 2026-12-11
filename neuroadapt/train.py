import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from .data import load, synthetic, calibration_split, CLASSES


def evaluate(X,y,groups,chunks,k=2,seed=42):
    if len(np.unique(groups)) < 3: raise ValueError('At least 3 participants required')
    records=[]; predictions=[]; skipped=[]
    for tr, held in LeaveOneGroupOut().split(X,y,groups):
        subject=str(groups[held[0]])
        assert not set(groups[tr]) & set(groups[held])
        if not np.array_equal(np.unique(y[tr]),CLASSES): raise ValueError('Training fold lacks a class')
        try: cal, test = calibration_split(y[held],chunks[held],k=k)
        except ValueError as e:
            skipped.append({'subject':subject,'reason':str(e)}); continue
        cal, test = held[cal], held[test]
        scaler=StandardScaler().fit(X[tr])
        a,b,c = scaler.transform(X[tr]),scaler.transform(X[cal]),scaler.transform(X[test])
        dummy=DummyClassifier(strategy='most_frequent').fit(a,y[tr])
        base=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed).fit(a,y[tr])
        w=np.r_[np.ones(len(tr)), np.full(len(cal),.1*len(tr)/len(cal))]
        adapted=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed).fit(np.vstack([a,b]),np.r_[y[tr],y[cal]],sample_weight=w)
        for name,model in [('majority',dummy),('zero_shot',base),('calibrated',adapted)]:
            pred=model.predict(c)
            records.append({'subject':subject,'model':name,'balanced_accuracy':balanced_accuracy_score(y[test],pred),'macro_f1':f1_score(y[test],pred,labels=CLASSES,average='macro',zero_division=0),'n_test':len(test),'n_calibration':len(cal) if name=='calibrated' else 0})
            predictions.extend({'subject':subject,'model':name,'chunk':int(chunks[i]),'true':int(y[i]),'pred':int(p)} for i,p in zip(test,pred))
    if not records: raise ValueError(f'No evaluable participants: {skipped}')
    return pd.DataFrame(records),pd.DataFrame(predictions),skipped


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path); p.add_argument('--synthetic',action='store_true'); p.add_argument('--out',type=Path,required=True); p.add_argument('--calibration',type=int,default=2); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    if args.synthetic == bool(args.data): p.error('Choose exactly one of --synthetic or --data')
    if args.calibration<1: p.error('Calibration must be positive')
    X,y,g,ch=synthetic(args.seed) if args.synthetic else load(args.data)
    r,pred,skipped=evaluate(X,y,g,ch,args.calibration,args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    r.to_csv(args.out/'per_subject.csv',index=False); pred.to_csv(args.out/'predictions.csv',index=False)
    summary=r.groupby('model')[['balanced_accuracy','macro_f1']].agg(['mean','std']); summary.to_csv(args.out/'summary.csv')
    paired=r.pivot(index='subject',columns='model',values='balanced_accuracy'); delta=(paired.calibrated-paired.zero_shot).to_numpy(); rng=np.random.default_rng(args.seed)
    boot=rng.choice(delta,size=(2000,len(delta)),replace=True).mean(1)
    meta={'data_kind':'SYNTHETIC — NOT scientific evidence' if args.synthetic else 'Tufts fNIRS2MW (user-supplied CSVs, eligibility unverified)','subjects_total':len(np.unique(g)),'subjects_evaluated':len(delta),'skipped':skipped,'calibration_per_class':args.calibration,'seed':args.seed,'mean_paired_delta':float(delta.mean()),'exploratory_subject_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),'python':platform.python_version(),'sklearn':sklearn.__version__}
    (args.out/'run.json').write_text(json.dumps(meta,indent=2))
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for _,row in paired.iterrows(): ax.plot([0,1],[row.zero_shot,row.calibrated],color='gray',alpha=.45,marker='o')
    ax.plot([0,1],[paired.zero_shot.mean(),paired.calibrated.mean()],marker='o',linewidth=3,label='Subject mean'); ax.axhline(.25,linestyle='--',label='Chance reference'); ax.set(xticks=[0,1],xticklabels=['Zero-shot','Calibrated'],ylabel='Balanced accuracy',ylim=(0,1),title='Synthetic smoke test' if args.synthetic else 'Held-out participant evaluation'); ax.legend(); fig.tight_layout(); fig.savefig(args.out/'paired_accuracy.png',dpi=160); plt.close(fig)
    for name,subset in pred.groupby('model'):
        pd.DataFrame(confusion_matrix(subset.true,subset.pred,labels=CLASSES),index=CLASSES,columns=CLASSES).to_csv(args.out/f'confusion_{name}.csv')
    print(json.dumps(meta,indent=2)); print(summary)

if __name__=='__main__': main()
