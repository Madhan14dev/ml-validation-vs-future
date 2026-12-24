import sys,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline as mp
from sklearn.compose import make_column_transformer as mct
from sklearn.preprocessing import OneHotEncoder as O,StandardScaler as S
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score as roc
d=pd.read_csv(sys.argv[1],sep=';'); y=(d.pop('y')=='yes').astype(int).values
d['cb']=(d.pdays!=999)*1; d['pdays']=d.pdays.where(d.pdays!=999,0); d=d.drop(columns='duration')
M=['emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed']; n=len(d)
for f,X in(('all',d),('nomacro',d.drop(columns=M)),('nomacro,nomonth',d.drop(columns=M+['month']))):
    c=X.select_dtypes(exclude='number').columns.tolist(); u=[k for k in X if k not in c]
    for nm,m in(('logreg',LR(C=.1,max_iter=1000)),('hgb',H(learning_rate=.05,max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=0))):
        o=[]
        for k in range(4,10):
            a,b=int(n*k/10),int(n*(k+1)/10)
            p=mp(mct((O(handle_unknown='ignore'),c),(S(),u),sparse_threshold=0),m).fit(X[:a],y[:a]).predict_proba(X[a:b])[:,1]
            o.append(round(roc(y[a:b],p),3))
        print(f'{f:16}{nm:7}',o,'mean',round(np.mean(o),3),flush=True)
print('rates',[y[int(n*k/10):int(n*(k+1)/10)].mean().round(3) for k in range(4,10)])
