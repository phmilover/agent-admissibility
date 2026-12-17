"""Public balanced design; least squares and LASSO coincide with soft thresholding here."""
import math
from statistics import mean

FIELDS=('resolved','escalate')
MASK='[Реплика клиента не расшифрована.]'
FIT=tuple(m for m in range(16) if m.bit_count()%2==1)
TEST=tuple(m for m in range(16) if m not in FIT)
ALPHA=0.1
EPS=1e-8

def sign(x):
    return int(x>EPS)-int(x< -EPS)

def x_value(mask,j):
    return 1 if mask & (1<<j) else -1

def ranks(v):
    return [1+sum(x<y for x in v)+(sum(x==y for x in v)-1)/2 for y in v]

def spearman(a,b):
    ra,rb=ranks(a),ranks(b)
    da=[x-mean(ra) for x in ra]; db=[x-mean(rb) for x in rb]
    denom=math.sqrt(sum(x*x for x in da)*sum(x*x for x in db))
    return sum(x*y for x,y in zip(da,db))/denom if denom else None

def top(effect):
    size=max(map(abs,effect))
    winners=[i for i,v in enumerate(effect) if abs(abs(v)-size)<=EPS]
    return winners[0] if size>EPS and len(winners)==1 else None

def estimate(y):
    if len(y)!=16 or not all(math.isfinite(v) for v in y):raise ValueError('16 finite mask responses required')
    mu=mean(y[m] for m in FIT)
    weights=[]
    for j in range(4):
        corr=mean(x_value(m,j)*(y[m]-mu) for m in FIT)
        weights.append(math.copysign(max(0,abs(corr)-ALPHA),corr))
    pred=lambda m:mu+sum(w*x_value(m,j) for j,w in enumerate(weights))
    loo=[y[15]-y[15^(1<<j)] for j in range(4)]
    effects=[2*w for w in weights]
    observed=[y[m] for m in TEST]
    recent=mean(y[m]*x_value(m,3) for m in FIT)
    return dict(presence_effects=effects,loo=loo,top=top(effects),loo_top=top(loo),mean=mu,
                full_observed=y[15],full_predicted=pred(15),rho=spearman(observed,[pred(m) for m in TEST]),
                latest_only_rho=spearman(observed,[mu+recent*x_value(m,3) for m in TEST]),
                test_mae=mean(abs(y[m]-pred(m)) for m in TEST))
