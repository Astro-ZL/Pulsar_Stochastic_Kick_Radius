#!/usr/bin/env python3
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
os.environ["MPLBACKEND"]="Agg"
import argparse,ast,hashlib,json,math,pickle,time,sys,multiprocessing as mp
from pathlib import Path

# Resolve inputs and output directories from the repository location.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents if (p / "config.json").is_file())
_archive_sys.path.insert(0, str(_archive_root / "scripts"))
from archive_paths import DATA as _archive_data, run_dir as _archive_run_dir

import numpy as np
from scipy.special import gamma
ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/"RUN_MANIFEST.json").read_text())
CFG=None
SOURCE_NS=None
OBS=None
OUT=None
STEPS=2000
BURN=600
CHECKPOINT_EVERY=200
def atomic_pickle(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    with open(tmp,"wb") as h:pickle.dump(value,h,pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    def clean(v):
        if isinstance(v,float) and not math.isfinite(v):return None
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean(x) for x in v]
        return v
    tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False));tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def setup(case,out_override=None):
    global CFG,SOURCE_NS,OBS,OUT
    CFG=MANIFEST["configurations"][case].copy()
    CFG["case"]=case
    p=ROOT/CFG["source_snapshot"]
    assert sha(p)==CFG["source_sha256"],"Source snapshot changed"
    source=p.read_text();tree=ast.parse(source)
    allowed=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
    SOURCE_NS={}
    exec(compile(ast.Module(body=allowed,type_ignores=[]),str(p),"exec"),SOURCE_NS)
    assert "simulate_full_population(5000, theta)" in source
    for filename,expected in MANIFEST["data_sha256"].items():
        assert sha(_archive_data/filename)==expected,"Input data changed"
    p=np.loadtxt(_archive_data/"period_1_new_77.txt")
    v=np.loadtxt(_archive_data/"vpec_lsr_samples_matrix_77x100.txt")
    assert len(p)==77 and v.shape==(77,100)
    OBS=(np.tile(np.log10(p)[:,None],(1,100)),np.log10(v*1e5))
    OUT=Path(out_override) if out_override else _archive_run_dir("mcmc_null/N77")/case
    (OUT/"chains").mkdir(parents=True,exist_ok=True)
def embed_null(theta):
    nv=CFG["n_velocity"]
    return np.array([*theta[:nv],10.0,0.0,0.5,0.5,*theta[nv:]],float)
def ll(theta):
    return float(SOURCE_NS["log_likelihood"](embed_null(theta),OBS))
def update_best(best,value,theta,chain_id,seed,step):
    if np.isfinite(value) and (best is None or value>best["logL_max"]):
        return {"logL_max":float(value),"theta":np.asarray(theta).tolist(),
            "chain_id_zero_based":int(chain_id),"chain_seed":None,"step_zero_based":int(step),
            "phase":"initial" if step<0 else "burn_in" if step<BURN else "post_burn"}
    return best
def run_chain(task):
    chain_id,seed,nsteps,burn=task
    path=OUT/"chains"/f"chain_{chain_id:04d}.pkl"
    if path.exists():
        state=pickle.loads(path.read_bytes())
        assert state["source_sha256"]==CFG["source_sha256"]
        assert state["chain_id"]==chain_id and state["seed"]==seed and state["nsteps"]==nsteps and state["burn"]==burn
        if state["complete"]:
            return {"chain_id":chain_id,"file":str(path),"acceptance":state["accepted"]/nsteps,
                "max_logL":state["best_evaluated"]["logL_max"]}
        np.random.set_state(state["rng_state"])
        initial_rng_state=state["initial_rng_state"]
        current=np.asarray(state["current_theta"])
        current_lp=float(state["current_logL"])
        chain=np.empty((nsteps,len(current)));chain[:state["completed_steps"]]=state["chain"]
        trace=np.empty(nsteps);trace[:state["completed_steps"]]=state["chain_logL"]
        proposals=np.empty(nsteps);proposals[:state["completed_steps"]]=state["proposal_logL"]
        accepted_mask=np.empty(nsteps,dtype=bool);accepted_mask[:state["completed_steps"]]=state["accepted_mask"]
        accepted=state["accepted"];best=state["best_evaluated"]
        initial_logL=state["initial_logL"];n_eval=state["n_evaluations"];begin=state["completed_steps"]
        runtime_before=state["runtime_seconds"]
    else:
        np.random.seed(None)
        initial_rng_state=np.random.get_state()
        initial=np.asarray(CFG["initial"],float)
        current=initial*(1+np.random.normal(0,0.01,len(initial)))
        current_lp=ll(current);n_eval=1
        if current_lp==-np.inf:
            current=initial.copy();current_lp=ll(current);n_eval+=1
        initial_logL=current_lp
        chain=np.empty((nsteps,len(current)));trace=np.empty(nsteps);proposals=np.empty(nsteps)
        accepted_mask=np.empty(nsteps,dtype=bool)
        accepted=0;begin=0;runtime_before=0.
        best=update_best(None,current_lp,current,chain_id,seed,-1)
    start=time.time()
    step_scale=np.asarray(CFG["proposal_steps"],float)
    def checkpoint(done,complete):
        record={"case":CFG["case"],"chain_id":chain_id,"seed":seed,"nsteps":nsteps,"burn":burn,
            "source_sha256":CFG["source_sha256"],"complete":complete,"completed_steps":done,
            "current_theta":current.copy(),"current_logL":current_lp,"initial_logL":initial_logL,
            "chain":chain[:done].copy(),"chain_logL":trace[:done].copy(),
            "proposal_logL":proposals[:done].copy(),"accepted_mask":accepted_mask[:done].copy(),
            "accepted":accepted,"best_evaluated":best,"n_evaluations":n_eval,
            "rng_state":np.random.get_state(),"initial_rng_state":initial_rng_state,"fixed_chain_seed":False,"runtime_seconds":runtime_before+time.time()-start}
        atomic_pickle(path,record)
    for i in range(begin,nsteps):
        proposal=current+np.random.normal(0,1,len(current))*step_scale
        proposed_lp=ll(proposal);n_eval+=1
        best=update_best(best,proposed_lp,proposal,chain_id,seed,i)
        did_accept=False
        if proposed_lp>-np.inf:
            with np.errstate(over="ignore",under="ignore"):
                ratio=1.0 if current_lp==-np.inf else np.exp(proposed_lp-current_lp)
            if np.random.rand()<ratio:
                current=proposal;current_lp=proposed_lp;accepted+=1;did_accept=True
        chain[i]=current;trace[i]=current_lp;proposals[i]=proposed_lp;accepted_mask[i]=did_accept
        if (i+1)%CHECKPOINT_EVERY==0:checkpoint(i+1,False)
    checkpoint(nsteps,True)
    return {"chain_id":chain_id,"file":str(path),"acceptance":accepted/nsteps,"max_logL":best["logL_max"]}
def basic_rhat(chains):
    n=chains.shape[1]
    h=np.concatenate([chains[:,:n//2,:],chains[:,n//2:,:]],axis=0)
    n=h.shape[1];w=h.var(axis=1,ddof=1).mean(axis=0);b=n*h.mean(axis=1).var(axis=0,ddof=1)
    return [float(np.sqrt(((n-1)/n*wi+bi/n)/wi)) if wi>0 else None for wi,bi in zip(w,b)]
def summarize():
    all_records=[]
    for i in range(CFG["n_chains"]):
        r=pickle.loads((OUT/"chains"/f"chain_{i:04d}.pkl").read_bytes())
        assert r["complete"] and r["completed_steps"]==STEPS
        all_records.append(r)
    raw_chains=np.stack([r["chain"][BURN:] for r in all_records])
    samples=raw_chains.reshape(-1,raw_chains.shape[-1])
    cols=CFG["columns"];q=np.quantile(samples,[.16,.5,.84],axis=0)
    best=max((r["best_evaluated"] for r in all_records),key=lambda x:x["logL_max"]).copy()
    post_best=None
    for r in all_records:
        idx=int(np.argmax(r["chain_logL"][BURN:]))+BURN
        candidate={"logL_max":float(r["chain_logL"][idx]),"theta":r["chain"][idx].tolist(),
            "chain_id_zero_based":int(r["chain_id"]),"chain_seed":None,"step_zero_based":idx,
            "phase":"post_burn_chain_state"}
        if post_best is None or candidate["logL_max"]>post_best["logL_max"]:post_best=candidate
    best.update({"parameter_names":cols,"n_sim":5000,"n_chains":CFG["n_chains"],"steps_per_chain":STEPS,
        "total_likelihood_evaluations":sum(r["n_evaluations"] for r in all_records),"includes_burn_in":True,
        "scope":"Highest actual initial/proposal log-likelihood evaluation encountered across all chains.",
        "likelihood_is_stochastic":True,"validated_global_maximum":False,
        "warning":"This stochastic recorded maximum is not the deterministic optimized maximum used for BIC.",
        "postburn_chain_maximum":post_best})
    acceptance=np.array([r["accepted"]/STEPS for r in all_records])
    diag={"basic_split_Rhat":dict(zip(cols,basic_rhat(raw_chains))),"n_chains":CFG["n_chains"],
          "postburn_steps_per_chain":STEPS-BURN,"mean_acceptance":float(acceptance.mean())}
    try:
        import arviz as az
        idata=az.from_dict(posterior={name:raw_chains[:,:,i] for i,name in enumerate(cols)})
        rank=az.rhat(idata,method="rank");bulk=az.ess(idata,method="bulk");tail=az.ess(idata,method="tail")
        diag["rank_normalized_Rhat"]={name:float(rank[name].values) for name in cols}
        diag["ESS_bulk"]={name:float(bulk[name].values) for name in cols}
        diag["ESS_tail"]={name:float(tail[name].values) for name in cols}
    except Exception as error:
        diag["arviz_error"]=str(error)
    pb=samples[:,cols.index("Pb_ms")];f=samples[:,cols.index("f_evo")];kw=samples[:,cols.index("k_w")]
    derived={"P0_rms_ms":np.quantile(pb,[.16,.5,.84]).tolist(),
             "T_before_selection_ms":np.quantile(pb*f,[.16,.5,.84]).tolist(),
             "Weibull_birth_scale_ms":np.quantile(pb/np.sqrt(gamma(1+2/kw)),[.16,.5,.84]).tolist()}
    derived_chains=np.stack([raw_chains[:,:,cols.index("Pb_ms")],
        raw_chains[:,:,cols.index("Pb_ms")]*raw_chains[:,:,cols.index("f_evo")]],axis=-1)
    diag["derived_basic_split_Rhat"]=dict(zip(("P0_rms_ms","T_before_selection_ms"),basic_rhat(derived_chains)))
    save={"model_name":CFG["model_name"],"n_obs":77,"description":"Full-sample 77-source null model with DeltaOmega_kick=0; original fresh-population MH likelihood",
        "columns":cols,"samples":samples,"best_theta_median":q[1],
        "percentile_16":q[0],"percentile_50":q[1],"percentile_84":q[2],"acceptance_rates":acceptance,
        "n_chains":CFG["n_chains"],"steps_per_chain":STEPS,"burn_in":BURN,
        "n_sim":5000,"fixed_simulation_cache":False,"fixed_chain_seed":False,"random_seed_policy":"OS entropy per chain; no fixed numeric seed","source_sha256":CFG["source_sha256"],
        "data_sha256":MANIFEST["data_sha256"],"logZ":None,"logZ_status":"not_computed_by_MCMC","logL_max_record":best,
        "convergence_diagnostics":diag,"derived_quantiles_16_50_84":derived}
    posterior=OUT/CFG["posterior_filename"];atomic_pickle(posterior,save)
    atomic_json(OUT/"logL_max.json",best)
    (OUT/"logL_max.txt").write_text(
        "Highest recorded stochastic log-likelihood; not a validated deterministic global optimum.\n"+
        "logL_max "+format(best["logL_max"],".16g")+"\n"+
        "logL_max_postburn_chain "+format(post_best["logL_max"],".16g")+"\n"+
        "parameter_names "+json.dumps(cols)+"\n"+
        "theta_at_logL_max "+json.dumps(best["theta"])+"\n"+
        "chain_id_zero_based "+str(best["chain_id_zero_based"])+"\n"+
        "step_zero_based "+str(best["step_zero_based"])+"\n")
    report={"case":CFG["case"],"n_obs":77,"n_sim":5000,"fixed_chain_seed":False,"fixed_simulation_cache":False,"posterior_file":str(posterior),"n_samples":len(samples),
        "quantiles_16_50_84":dict(zip(cols,q.T.tolist())),"derived":derived,"diagnostics":diag,
        "logL_max":best["logL_max"],"logL_max_postburn_chain":post_best["logL_max"],
        "logL_max_metadata":str(OUT/"logL_max.json"),"finished_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    atomic_json(OUT/"RESULTS.json",report)
    (OUT/"MODEL_COMPLETE").write_text(report["finished_at"]+"\n")
    print("MODEL_COMPLETE",json.dumps({"case":CFG["case"],"n_samples":len(samples),"logL_max":best["logL_max"],"mean_acceptance":diag["mean_acceptance"]}),flush=True)
def preflight():
    records=[]
    for case in MANIFEST["configurations"]:
        setup(case,_archive_run_dir("mcmc_null/N77/preflight")/case)
        theta=np.array(CFG["initial"],float)
        assert SOURCE_NS["log_prior"](embed_null(theta))==0.
        values=[ll(theta),ll(theta)]
        assert np.isfinite(values).all()
        result=run_chain((0,None,4,1))
        saved=pickle.loads(Path(result["file"]).read_bytes())
        assert saved["complete"] and saved["chain"].shape==(4,len(theta))
        actual=max(saved["initial_logL"],float(np.max(saved["proposal_logL"])))
        assert actual==saved["best_evaluated"]["logL_max"]
        assert np.isfinite(saved["chain_logL"]).all()
        assert saved["seed"] is None and saved["fixed_chain_seed"] is False
        if not records:
            second=run_chain((1,None,4,1))
            second_state=pickle.loads(Path(second["file"]).read_bytes())
            assert not np.array_equal(saved["initial_rng_state"][1],second_state["initial_rng_state"][1]),"Independent chains reused an RNG state"
        records.append({"case":case,"n_parameters":len(theta),"fresh_logL_repeats":values,
            "four_step_chain_logL_max":actual,"source_sha256":CFG["source_sha256"]})
        print("PREFLIGHT_OK",case,flush=True)
    report={"passed":True,"fixed_chain_seed":False,"random_seed_policy":"OS entropy per chain; no fixed numeric seeds","at":time.strftime("%Y-%m-%dT%H:%M:%S%z"),"records":records}
    atomic_json(_archive_run_dir("mcmc_null/N77/preflight")/"PREFLIGHT_VALIDATION.json",report)
    print("ALL_PREFLIGHT_CHECKS_PASSED",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",choices=list(MANIFEST["configurations"]))
    parser.add_argument("--workers",type=int)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--execute-fit",action="store_true")
    args=parser.parse_args()
    if args.preflight:preflight();sys.exit(0)
    if not args.execute_fit:parser.error("Use --execute-fit to launch sampling")
    if not args.case:parser.error("--case is required")
    setup(args.case)
    workers=args.workers or min(CFG["workers"],mp.cpu_count())
    if workers<1:parser.error("Workers must be positive")
    if (OUT/"MODEL_COMPLETE").exists():
        print("ALREADY_COMPLETE",args.case,flush=True);sys.exit(0)
    tasks=[(i,None,STEPS,BURN) for i in range(CFG["n_chains"])]
    print("MODEL_START",json.dumps({"case":args.case,"workers":workers,"chains":CFG["n_chains"],
          "steps":STEPS,"burn":BURN,"n_sim":5000,"fixed_cache":False}),flush=True)
    done=0;start=time.time()
    with mp.get_context("fork").Pool(processes=workers) as pool:
        for result in pool.imap_unordered(run_chain,tasks):
            done+=1
            atomic_json(OUT/"PROGRESS.json",{"case":args.case,"completed_chains":done,
                "total_chains":len(tasks),"last_chain":result,"elapsed_seconds":time.time()-start,
                "updated_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            if done==1 or done%10==0 or done==len(tasks):
                print("CHAINS_COMPLETED",done,"/",len(tasks),flush=True)
    summarize()
