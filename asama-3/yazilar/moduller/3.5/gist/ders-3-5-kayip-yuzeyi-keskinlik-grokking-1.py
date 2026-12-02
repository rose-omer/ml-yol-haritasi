import sys, time, json, torch, torch.nn as nn, torch.nn.functional as F
wd=float(sys.argv[1]); frac=float(sys.argv[2]); seed=int(sys.argv[3]); steps=int(sys.argv[4]); out=sys.argv[5]
p=97; dev="cuda"
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
a=torch.arange(p).repeat_interleave(p); b=torch.arange(p).repeat(p)
X=torch.stack([a,b,torch.full_like(a,p)],1); Y=(a+b)%p
g=torch.Generator().manual_seed(seed); perm=torch.randperm(p*p,generator=g)
ntr=int(frac*p*p); tr,va=perm[:ntr],perm[ntr:]
Xtr,Ytr,Xva,Yva=[t.to(dev) for t in (X[tr],Y[tr],X[va],Y[va])]
class Net(nn.Module):
    def __init__(s,d=128,h=4,L=2):
        super().__init__(); s.emb=nn.Embedding(p+1,d); s.pos=nn.Parameter(torch.randn(3,d)*0.02)
        layer=nn.TransformerEncoderLayer(d,h,4*d,dropout=0.0,batch_first=True,norm_first=True,activation="relu")
        s.enc=nn.TransformerEncoder(layer,L,enable_nested_tensor=False); s.ln=nn.LayerNorm(d); s.out=nn.Linear(d,p)
        s.register_buffer("mask",torch.triu(torch.ones(3,3,dtype=torch.bool),1))
    def forward(s,x):
        h=s.emb(x)+s.pos; h=s.enc(h,mask=s.mask); return s.out(s.ln(h[:,-1]))
m=Net().to(dev)
opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=wd,betas=(0.9,0.98))
print(f"wd={wd} frac={frac} seed={seed} egitim={ntr} dogrulama={len(va)} parametre={sum(q.numel() for q in m.parameters())}",flush=True)
log=[]; t0=time.time()
def ev(step,loss_tr):
    m.eval()
    with torch.no_grad():
        ltr=F.cross_entropy(m(Xtr),Ytr).item(); atr=(m(Xtr).argmax(1)==Ytr).float().mean().item()
        lva=F.cross_entropy(m(Xva),Yva); ava=(m(Xva).argmax(1)==Yva).float().mean().item()
    m.train(); r=dict(step=step,tr_acc=atr,va_acc=ava,tr_loss=ltr,va_loss=lva.item(),t=round(time.time()-t0,1)); log.append(r); return r
ev(0,0)
for step in range(1,steps+1):
    opt.zero_grad(set_to_none=True); loss=F.cross_entropy(m(Xtr),Ytr); loss.backward(); opt.step()
    if step%100==0 or step in (1,3,10,30,300,1000):
        r=ev(step,loss.item())
        if step%2000==0 or step in (1,100,1000): print(r,flush=True)
        if r["tr_acc"]==1.0 and r["va_acc"]>=0.999 and step%100==0 and len([l for l in log if l["va_acc"]>=0.999])>=5: print("erken durdu: dogrulama ~1",flush=True); break
json.dump(log,open(out,"w"))
print("bitti",round(time.time()-t0,1),"s",flush=True)
