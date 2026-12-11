import numpy as np
import pandas as pd
from neuroadapt.data import synthetic, calibration_split, load, CHANNELS
from neuroadapt.train import evaluate

def test_purge():
    _,y,g,ch=synthetic(); idx=g==g[0]; y,ch=y[idx],ch[idx]
    cal,test=calibration_split(y,ch)
    assert len(cal)==8
    assert np.all(np.abs(ch[cal,None]-ch[test])>=50)
    assert set(y[test])=={0,1,2,3}

def test_evaluation():
    r,p,skipped=evaluate(*synthetic()); assert len(r)==18 and not skipped
    assert r.balanced_accuracy.between(0,1).all()
    assert np.allclose(r[r.model=='majority'].balanced_accuracy,.25)
    assert p.groupby(['subject','model']).size().unstack().nunique(axis=1).eq(1).all()

def test_loader(tmp_path):
    frame=pd.DataFrame(np.ones((150,8)),columns=CHANNELS); frame['chunk']=0; frame['label']=2
    frame.to_csv(tmp_path/'participant.csv',index=False)
    X,y,g,ch=load(tmp_path); assert X.shape==(1,32) and y.tolist()==[2]
