"""Fast, reproducible fixed-feature IFB validation; optional CUDA workers."""
import argparse, csv, json, os, platform, subprocess, sys, time, threading
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import psutil
from tqdm.auto import tqdm


SCALING_K = (100, 500, 1000, 1500, 2000)


def work_total(mode, B, reps, cases=1):
    # A draw applied to one score matrix = one logical unit, not equal elapsed time.
    return cases * (reps * ((3 if mode == "audit" else 1) * B + 1) + 1)


class Progress:
    def __init__(self, total, out, desc, quiet=False):
        self.total, self.done, self.stage = total, 0, "starting"
        self.path = out / "progress.json"
        out.mkdir(parents=True, exist_ok=True)
        self.bar = tqdm(total=total, desc=desc, unit="step", dynamic_ncols=True,
                        mininterval=.25, disable=quiet)
        self.last = 0.
        self.publish(force=True)

    def publish(self, force=False):
        now = time.monotonic()
        if force or now-self.last >= .25:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(done=self.done, total=self.total, stage=self.stage,
                                           percent=100*self.done/self.total)))
            tmp.replace(self.path)
            self.last = now

    def set_stage(self, stage):
        self.stage = stage
        self.bar.set_postfix_str(stage, refresh=False)
        self.publish(force=True)

    def advance(self, amount):
        self.done += amount
        if self.done > self.total:
            raise RuntimeError("progress exceeds scheduled work")
        self.bar.update(amount)
        self.publish()

    def close(self, success=False):
        if success and self.done != self.total:
            raise RuntimeError("progress accounting mismatch")
        self.stage = "complete" if success else "interrupted/failed"
        self.publish(force=True)
        self.bar.set_postfix_str(self.stage, refresh=False)
        self.bar.close()


def by(p):
    p = np.asarray(p, float)
    p = np.where(np.isfinite(p) & (p >= 0) & (p <= 1), p, 1.)
    k = len(p); ix = np.argsort(p); h = np.sum(1/np.arange(1, k+1))
    q = np.minimum(1, np.minimum.accumulate((p[ix]*k*h/np.arange(1,k+1))[::-1])[::-1])
    out = np.empty(k); out[ix] = q
    return out


def design(n, k, rho, effect, seed, tau=.25):
    rng = np.random.default_rng(seed)
    a = max(1, k//10); low = (k-a)//2
    truth = np.r_[np.full(low,tau*(1-effect)), np.full(k-a-low,tau), np.full(a,tau*(1+effect))]
    rng.shuffle(truth)
    def u():
        x = rng.random((n,k)); shared = rng.random((n,1))
        return np.where(rng.random((n,1)) < rho, shared, x)
    h = np.where(u()<.5,-1.,1.) * np.sqrt(np.where(u()<.5,.5,1.5))
    y = h*np.sqrt(truth) + np.sqrt(3)*(2*u()-1)
    return h,y,truth


def fit(h,y):
    # Sum of independent output losses (half squared error), diagonal Hessian.
    b=h*h; Q=b.mean(0); w=(h*y).mean(0)/Q; e=h*w-y
    a=w*w*e*e; A=a.mean(0); q=A*Q
    direct=(a-A)*Q+(b-Q)*A
    v=Q*(2*w*e*e+2*w*w*e*h).mean(0)
    return q, direct-(e*h)*(v/Q), direct


def root(q,phi,tau):
    n=len(phi); sd=phi.std(0); ok=np.isfinite(q)&np.isfinite(sd)&(sd>1e-12)&np.isfinite(phi).all(0)
    t=np.zeros_like(q); z=np.zeros_like(phi)
    t[ok]=np.sqrt(n)*(q[ok]-tau)/sd[ok]
    z[:,ok]=(phi[:,ok]-phi[:,ok].mean(0))/(np.sqrt(n)*sd[ok])
    return t,z,sd,ok


def tails(roots,B,seed,device='cpu',batch=64,kind='multinomial',progress=None):
    rng=np.random.default_rng(seed); n=len(roots[0][1]); k=len(roots[0][0]); counts=np.zeros((len(roots),2,k),np.int64)
    valid=[r[3].copy() for r in roots]
    if device!='cpu':
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        g=torch.Generator(device=device).manual_seed(seed)
        zz=[torch.as_tensor(r[1],device=device,dtype=torch.float64) for r in roots]
        tt=[torch.as_tensor(r[0],device=device,dtype=torch.float64) for r in roots]
    for i in range(0,B,batch):
        m=min(batch,B-i)
        if device=='cpu':
            c=(rng.multinomial(n,np.full(n,1/n),size=m).astype(float)-1 if kind=='multinomial' else rng.standard_normal((m,n)))
        else:
            if kind=='multinomial':
                ix=torch.randint(n,(m,n),device=device,generator=g)
                c=torch.zeros((m,n),device=device,dtype=torch.float64).scatter_add_(1,ix,torch.ones_like(ix,dtype=torch.float64))-1
            else: c=torch.randn((m,n),device=device,dtype=torch.float64,generator=g)
        for j,r in enumerate(roots):
            if device=='cpu':
                v=c@r[1]; counts[j,0]+=(v>=r[0]).sum(0); counts[j,1]+=(v<=r[0]).sum(0); valid[j]&=np.isfinite(v).all(0)
            else:
                v=c@zz[j]; counts[j,0]+=(v>=tt[j]).sum(0).cpu().numpy(); counts[j,1]+=(v<=tt[j]).sum(0).cpu().numpy(); valid[j]&=torch.isfinite(v).all(0).cpu().numpy()
        if progress is not None: progress.advance(m*len(roots))
    return [np.where(ok,(c+1)/(B+1),1.) for ok,c in zip(valid,counts)]


def metrics(p,truth,tau,alpha,direction):
    boundary=np.isclose(truth,tau,rtol=0,atol=1e-12)
    null=truth<=tau+1e-12 if direction=='forward' else truth>=tau-1e-12
    r=by(p)<=alpha; R=int(r.sum()); V=int((r&null).sum())
    return dict(FDP=V/max(R,1),power=float(r[~null].mean()),type1=float((p[null]<=alpha).mean()),boundary_type1=float((p[boundary]<=alpha).mean()),discoveries=R,false_discoveries=V)


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def execute(n,k,B,reps,rho,effect,seed,device,out,mode,progress=None):
    out.mkdir(parents=True,exist_ok=True); rows=[]; times=[]; proc=psutil.Process(); tau=.25; alpha=.05
    if device!='cpu':
        import torch
    for rep in range(reps):
        if progress: progress.set_stage(f"K={k} rep {rep+1}/{reps}: preparation")
        s=int(np.random.SeedSequence([seed,n,k,rep]).generate_state(1)[0]); start=time.perf_counter()
        stop=threading.Event(); peak=[proc.memory_info().rss]
        def monitor():
            while not stop.wait(.01): peak[0]=max(peak[0],proc.memory_info().rss)
        watcher=threading.Thread(target=monitor,daemon=True); watcher.start()
        if device!='cpu': torch.cuda.reset_peak_memory_stats(device)
        h,y,truth=design(n,k,rho,effect,s); q,phi,direct=fit(h,y)
        full=root(q,phi,tau); base=root(q,direct,tau)
        prep=time.perf_counter()-start; t0=time.perf_counter()
        if progress: progress.set_stage(f'K={k} rep {rep+1}/{reps}: multinomial')
        pairs=tails([full,base] if mode=='audit' else [full],B,s,device,progress=progress)
        methods=[('multinomial-IFB',pairs[0],full)]
        if mode=='audit':
            if progress: progress.set_stage(f'K={k} rep {rep+1}/{reps}: Gaussian')
            methods.extend([('direct-score-bootstrap',pairs[1],base),('gaussian-IFB',tails([full],B,s+1,device,kind='gaussian',progress=progress)[0],full),('normal-IFB',np.where(full[3],np.array([ndtr(-full[0]),ndtr(full[0])]),1.),full)])
        if device!='cpu': torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start; stop.set(); watcher.join(); peak[0]=max(peak[0],proc.memory_info().rss)
        times.append(dict(rep=rep,n=n,K=k,B=B,prep_s=prep,resampling_s=time.perf_counter()-t0,total_s=elapsed,rss_sampled_peak_MiB=peak[0]/2**20,gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if device!='cpu' else 0))
        for name,pair,rt in methods:
            coverage=float(np.mean(np.abs(q[rt[3]]-truth[rt[3]])<=1.96*rt[2][rt[3]]/np.sqrt(n))) if rt[3].any() else float('nan')
            for d,p in zip(('forward','reverse'),pair):
                rows.append(dict(rep=rep,seed=s,n=n,K=k,B=B,rho=rho,effect=effect,method=name,direction=d,coverage=coverage,bias=float(np.mean(q-truth)),rmse=float(np.sqrt(np.mean((q-truth)**2))),**metrics(p,truth,tau,alpha,d)))
        write_csv(out/'replicates.csv',rows); write_csv(out/'timing.csv',times)
        if progress: progress.advance(1)
        else: print(f'{mode} K={k} rep={rep+1}/{reps} {elapsed:.3f}s',flush=True)
    if progress: progress.set_stage(f"K={k}: writing summary")
    summary=[]
    for m,d in sorted({(x['method'],x['direction']) for x in rows}):
        group=[x for x in rows if x['method']==m and x['direction']==d]; a=dict(method=m,direction=d,reps=len(group),n=n,K=k,B=B,rho=rho,effect=effect)
        for key in ('FDP','power','type1','boundary_type1','coverage','bias','rmse'):
            v=np.array([x[key] for x in group]); a[key+'_mean']=float(v.mean()); a[key+'_mcse']=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else float('nan')
        summary.append(a)
    write_csv(out/'summary.csv',summary)
    (out/'metadata.json').write_text(json.dumps(dict(seed=seed,n=n,K=k,B=B,reps=reps,rho=rho,effect=effect,device=device,alpha=alpha,tau=tau,python=sys.version,platform=platform.platform(),numpy=np.__version__,minimum_BY_rank=int(np.ceil(k*np.sum(1/np.arange(1,k+1))/(alpha*(B+1)))),scope='fixed-feature multi-output regression; not full-network IFB'),indent=2))

    if progress: progress.advance(1)


def self_test():
    np.testing.assert_allclose(by([.01,.04,.2]),[.055,.11,.3666666666666667])
    h,y,truth=design(90,20,.3,.3,42); q,phi,direct=fit(h,y)
    # Finite difference of weighted empirical functional along contamination direction.
    eps=1e-6; weights=np.full(len(h),(1-eps)/len(h)); weights[0]+=eps
    Q=weights@(h*h); w=(weights@(h*y))/Q; e=h*w-y
    qe=Q*(weights@(w*w*e*e))
    np.testing.assert_allclose((qe-q)/eps,phi[0],rtol=2e-3,atol=2e-5)
    np.testing.assert_allclose(phi.mean(0),0,atol=1e-12)
    t,z,sd,ok=root(q,np.zeros_like(phi),.25); assert not ok.any()
    rt=root(q,phi,.25); p=tails([rt],99,1)[0]; assert p.min()>=.01 and p.max()<=1
    # Product score invariance for a fixed fitted function under scalar rescaling.
    w0=(h*y).mean(0)/(h*h).mean(0); e=h*w0-y; c=2.3
    np.testing.assert_allclose(((w0/c)**2*e**2).mean(0)*((c*h)**2).mean(0),q)
    print('5 checks passed: BY, influence derivative/centering, zero variance, bootstrap grid, scaling')


def run_dual(a, devices=("cuda:0", "cuda:1")):
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[]; status={}; completed={}; stages={}
    plan=[('audit',devices[0],a.n,a.reps,1),('scaling',devices[1],1000,3,len(SCALING_K))]
    totals={mode:work_total(mode,a.B,reps,cases) for mode,dev,n,reps,cases in plan}
    bar=tqdm(total=sum(totals.values()),desc="Overall work",unit="step",dynamic_ncols=True,mininterval=.25)
    try:
        for mode,dev,n,reps,cases in plan:
            folder=a.out/mode; folder.mkdir(exist_ok=True)
            (folder/'progress.json').unlink(missing_ok=True)
            cmd=[sys.executable,'-m','neunet_fast.runner','--mode',mode,'--device',dev,'--n',str(n),'--K',str(a.K),'--B',str(a.B),'--reps',str(reps),'--seed',str(a.seed),'--rho',str(a.rho),'--effect',str(a.effect),'--out',str(folder),'--quiet-progress']
            log=(a.out/(mode+'.log')).open('w')
            try: job=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            except BaseException: log.close(); raise
            jobs.append((mode,job,log))
        while True:
            for mode,job,_ in jobs:
                try:
                    state=json.loads((a.out/mode/'progress.json').read_text())
                    if state['total']!=totals[mode]: raise ValueError('unexpected total')
                    completed[mode]=max(completed.get(mode,0),min(totals[mode],int(state['done'])))
                    stages[mode]=state['stage']
                except (OSError,ValueError,KeyError): pass
                rc=job.poll()
                if rc is not None:
                    status[mode]=rc
                    if rc==0 and completed.get(mode,0)!=totals[mode]:
                        try:
                            final=json.loads((a.out/mode/'progress.json').read_text())
                            if final['done']==final['total']==totals[mode] and final['stage']=='complete':
                                completed[mode]=totals[mode]; stages[mode]='complete'
                        except (OSError,ValueError,KeyError): pass
                        if completed.get(mode,0)!=totals[mode]: status[mode]=1
            bar.set_postfix_str(' | '.join(f"{dev} {mode}: {100*completed.get(mode,0)/totals[mode]:.1f}% ({'failed' if status.get(mode,0)!=0 else stages.get(mode,'starting')})" for mode,dev,*_ in plan), refresh=False)
            bar.update(sum(completed.values())-bar.n)
            bar.refresh()
            if len(status)==len(jobs): break
            time.sleep(.5)
    finally:
        for mode,job,log in jobs:
            if job.poll() is None:
                job.terminate()
                try: job.wait(timeout=10)
                except subprocess.TimeoutExpired: job.kill(); job.wait()
            status.setdefault(mode,job.returncode); log.close()
        bar.close()
        (a.out/'job_status.json').write_text(json.dumps(status,indent=2))
    if any(status.values()): raise SystemExit(1)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=['audit','scaling','self-test','dual'],default='audit'); p.add_argument('--device',default='cpu'); p.add_argument('--n',type=int,default=5000); p.add_argument('--K',type=int,default=2000); p.add_argument('--B',type=int,default=4999); p.add_argument('--reps',type=int,default=10); p.add_argument('--rho',type=float,default=.3); p.add_argument('--effect',type=float,default=.3); p.add_argument('--seed',type=int,default=20261217); p.add_argument('--out',type=Path,default=Path('runs')); p.add_argument('--quiet-progress',action='store_true',help=argparse.SUPPRESS); p.add_argument('--upload',action='store_true',help='Publish successful dual run to the public GitHub repository')
    a=p.parse_args(argv)
    if a.upload and a.mode!='dual': p.error('--upload requires --mode dual')
    if a.mode=='self-test': self_test(); return
    if a.n<3 or a.K<10 or a.B<1 or a.reps<1 or not 0<=a.rho<=1 or not 0<a.effect<1: p.error('invalid design')
    if a.mode=='dual':
        import torch
        if torch.cuda.device_count()<2: p.error('dual mode needs two visible GPUs')
        if a.upload:
            if a.out.exists() and any(a.out.iterdir()):
                p.error('For upload, choose a fresh output directory.')
            from .publish import get_token, publish
            token=get_token()
        run_dual(a)
        if a.upload: publish(a.out,token)
        return
    sizes=SCALING_K if a.mode=='scaling' else [a.K]
    progress=Progress(work_total(a.mode,a.B,a.reps,len(sizes)),a.out,a.mode,quiet=a.quiet_progress)
    success=False
    try:
        for k in sizes:
            execute(a.n,k,a.B,a.reps,a.rho,a.effect,a.seed,a.device,a.out/f'K{k}',a.mode,progress)
        success=True
    finally: progress.close(success)


if __name__=='__main__': main()
