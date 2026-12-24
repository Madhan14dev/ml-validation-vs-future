import sys,warnings,numpy as np,pandas as pd,torch,torch.nn as nn
warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import average_precision_score as ap,roc_auc_score as roc,log_loss,brier_score_loss as bs
from sklearn.model_selection import train_test_split as tts
torch.set_num_threads(1)
split,feat=sys.argv[2:4]
d=pd.read_csv(sys.argv[1],sep=';'); y=(d.pop('y')=='yes').astype(int).values
d['contacted_before']=(d.pdays!=999).astype(int); d['pdays']=d.pdays.where(d.pdays!=999,0)
macro=['emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed']
if feat!='leaky': d=d.drop(columns='duration')
if feat=='nomacro': d=d.drop(columns=macro)
cat=d.select_dtypes(exclude='number').columns.tolist(); num=[c for c in d if c not in cat]
n=len(d); idx=np.arange(n)
if split=='random':
    a,te=tts(idx,test_size=.2,stratify=y,random_state=0); tr,va=tts(a,test_size=.25,stratify=y[a],random_state=0)
else: tr,va,te=idx[:int(.6*n)],idx[int(.6*n):int(.8*n)],idx[int(.8*n):]
def rep(name,p,s=''):
    t=y[te]; k=int(.2*len(t)); top=t[np.argsort(-p,kind='stable')[:k]]
    print(f'{split:8}{feat:8}{name:9}{s!s:3} base={t.mean():.3f} AP={ap(t,p):.4f} ROC={roc(t,p):.4f} LL={log_loss(t,p):.4f} Brier={bs(t,p):.4f} meanp={p.mean():.3f} cap20={top.sum()/t.sum():.3f} prec20={top.mean():.3f}',flush=True)
print(split,feat,'n',len(tr),len(va),len(te),'rates',y[tr].mean().round(3),y[va].mean().round(3))
rep('prior',np.full(len(te),y[tr].mean()))
pre=lambda:make_column_transformer((OneHotEncoder(handle_unknown='ignore'),cat),(StandardScaler(),num),sparse_threshold=0)
def best(ms): return min(ms,key=lambda m:log_loss(y[va],m.predict_proba(d.iloc[va])[:,1]))
m=best([make_pipeline(pre(),LogisticRegression(C=c,max_iter=1000)).fit(d.iloc[tr],y[tr]) for c in(.01,.1,1)]); rep('logreg',m.predict_proba(d.iloc[te])[:,1])
op=lambda:make_column_transformer((OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),cat),(StandardScaler(),num))
m=best([make_pipeline(op(),H(learning_rate=lr,max_iter=it,max_leaf_nodes=15,early_stopping=False,random_state=0)).fit(d.iloc[tr],y[tr]) for lr,it in((.05,60),(.05,150),(.05,300))]); rep('hgb',m.predict_proba(d.iloc[te])[:,1])
ct=op().fit(d.iloc[tr]); X=ct.transform(d); C=torch.tensor(X[:,:len(cat)]+1).long(); N=torch.tensor(X[:,len(cat):]).float(); Y=torch.tensor(y).float()
card=[len(c)+1 for c in ct.transformers_[0][1].categories_]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.ModuleList(nn.Embedding(c,min(8,(c+1)//2)) for c in card)
        w=sum(e.embedding_dim for e in s.e)+len(num)
        s.f=nn.Sequential(nn.Linear(w,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(s,c,x): return s.f(torch.cat([e(c[:,i]) for i,e in enumerate(s.e)]+[x],1)).squeeze(1)
L=nn.BCEWithLogitsLoss()
for seed in range(5):
    torch.manual_seed(seed); net=Net(); o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-3); bv,bad,st=9,0,None
    for ep in range(40):
        net.train()
        for b in torch.tensor(tr)[torch.randperm(len(tr))].split(256):
            o.zero_grad(); L(net(C[b],N[b]),Y[b]).backward(); o.step()
        net.eval()
        with torch.no_grad(): v=L(net(C[va],N[va]),Y[va]).item()
        if v<bv: bv,bad,st,be=v,0,{k:t.clone() for k,t in net.state_dict().items()},ep+1
        else:
            bad+=1
            if bad==5: break
    net.load_state_dict(st)
    with torch.no_grad(): rep('mlp',torch.sigmoid(net(C[te],N[te])).numpy().astype(float),f'{seed}/e{be}')
