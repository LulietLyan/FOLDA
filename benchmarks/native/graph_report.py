"""Export or reproduce the graph experiments with Python's standard library."""
import csv
import gzip
from hashlib import sha256
import io
import json
from math import ceil,floor,isclose,isfinite
from pathlib import Path
from statistics import median,geometric_mean as geo
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler/folda"))
from graph_cost import Shape,options,train,solve
from graph_bound import proven,split_floor,validate_prices

DEST = ROOT/"results/native"
METHODS = ("independent","rank","whole","predict","once","cap")
SEEDS = (34031,34057,34061)


def check(value,why):
    if not value:
        raise ValueError(why)


def archive(source,device):
    def read(p):
        return list(map(json.loads,p.read_bytes().splitlines()))
    if source is None:
        return json.loads(gzip.decompress((DEST/f"graph-{device}.json.gz").read_bytes()))
    root = source/("ready_mac" if device=="m4" else "ready_linux")
    c,t,p,f = [root/name for name in ("graph","trial","prune","confirm")]
    manifest = {}
    for folder in (c,t,p,f):
        manifest[folder.name] = {s.split()[1]:s.split()[0] for s in (folder/"manifest").read_text().splitlines()}
    blob = (c/"model.json").read_bytes()
    check(all(manifest[name]["graph/model.json"]==sha256(blob).hexdigest() for name in ("trial","prune","confirm")),
          "changed model")
    deps = (c/"deps").read_text().lower()
    check(not any(x in deps for x in ("accelerate","blas","sgemm","dgemm","vdsp")),"BLAS linkage")
    versions = [line for line in (c/"job.log").read_text().splitlines()
                if line.startswith(("torch ","Python ","Apple clang version","clang version ","ProductVersion:",
                                    "hw.memsize:","Vendor ID:","L2 cache:","userspace","CPU(s):"))]
    return dict(model=json.loads(blob),manifest=manifest,versions=versions,
                deps_sha256=sha256((c/"deps").read_bytes()).hexdigest(),
                training=json.loads((c/"training.json").read_bytes()),test=read(c/"test.jsonl"),
                trial=read(t/"data.jsonl"),stress=json.loads((t/"stress.json").read_bytes()),
                pruning=read(p/"data.jsonl"),confirm=read(f/"data.jsonl"))


def times(r,n,names):
    check(set(r["forward"])==set(names),"method coverage")
    for key,seq in r["forward"].items():
        check(len(seq)==n and all(isfinite(x) and x>0 for x in seq),"timing count")
        for sec in ("pre","post"):
            err = r[sec][key]
            check(len(err)==2 and all(0<=x<1.e-4 for x in err),"numerical error")


def calibration(data,device,output):
    m = data["model"]
    validate_prices(m)
    check(m["binary"]==data["manifest"]["graph"]["graph/native.so"],"binary")
    training,test = data["training"],data["test"]
    check([r["seed"] for r in training]==list(range(31001,31029)),"calibration seeds")
    check([r["seed"] for r in test]==[32003,32027,32051]*12,"holdout seeds")
    pairs = {tuple(r["shape"][:2]) for r in training}
    check(len(pairs)==28 and not pairs.intersection(tuple(r["shape"][:2]) for r in test),"split")
    for r in training+test:
        s = Shape(*r["shape"])
        times(r,11 if r["seed"]<32000 else 30,s.modes(m["tile"],m["sme"],m["workers"]))
        check(len(r["pack_ns"])==5 and min(r["pack_ns"])>0,"pack")
    fitted = train(training,m["tile"],m["sme"],m["workers"])
    for name,coeff in dict(pack=m["pack"],**m["rates"]).items():
        ref = fitted["pack"] if name=="pack" else fitted["rates"][name]
        check(len(ref)==len(coeff) and all(isclose(a,b,abs_tol=1.e-8,rel_tol=1.e-7)
                                           for a,b in zip(coeff,ref)),"refit")
    observed,relative,loss = [],[],[]
    for i in range(0,len(test),3):
        group = test[i:i+3]
        s = Shape(*group[0]["shape"])
        check(all(s==Shape(*r["shape"]) for r in group),"test shapes")
        pred = {a.key.split(".")[1]:a.forward for a in options("a",1,s,m)}
        real = {key:median(median(r["forward"][key][5:]) for r in group) for key in pred}
        best,choice = min(real,key=real.get),min(pred,key=pred.get)
        loss.append(real[choice]/real[best])
        relative.extend(abs(pred[k]/v-1) for k,v in real.items())
        observed.append((real,choice))
        output.append([device,s.m,s.k,s.q,s.d,s.w,choice,best,round(pred[choice]),real[choice],
                       real[best],f"{loss[-1]:.6f}"])
    fixed = min(set.intersection(*(set(r) for r,_ in observed)),
                key=lambda name:(geo(r[name] for r,_ in observed),name))
    print(device,"calibration ms",round(m["calibration_ns"]/1e6,2),
          "hits",sum(v==1 for v in loss),"mean/max ratio",round(geo(loss),5),round(max(loss),5),
          "fixed",fixed,round(geo(r[fixed]/r[choice] for r,choice in observed),5),
          "median/p90 absolute relative error",round(median(relative),5),
          round(sorted(relative)[ceil(.9*len(relative))-1],5))
    return pairs


def table_for(step,model):
    table = []
    for prefix,mask,values in step["specs"]:
        i,b,w = map(int,prefix.split("-"))
        shape = Shape(*values)
        check(b==mask and shape.w==w and bin(b).count("1")==shape.q,"candidate")
        if i==len(table):
            table.append([0,[]])
        table[i][0] = max(table[i][0],shape.q)
        table[i][1].extend(options(prefix,mask,shape,model))
    check(sum(len(opts) for _,opts in table)==step["candidates"],"candidate count")
    return table


def replay(stats,model,missing=None):
    for step in stats["attempts"]:
        tab = table_for(step,model)
        cap = stats["budget"]
        if cap is not None:
            check(cap==missing+1,"cap boundary")
            cap -= stats["activation"]
            check(solve(tab,stats["calls"],cap-1) is None,"infeasible below cap")
        plan = solve(tab,stats["calls"],cap)
        check(plan is not None and list(plan.keys)==step["keys"] and plan.bank==step["bank"]
              and plan.arena==step["arena"] and isclose(plan.ns,step["ns"]),"cover replay")
    check(stats["managed_bytes"]==stats["activation"]+plan.bank+plan.arena,"payload")
    check(max(step["errors"])<1.e-4,"compiler validation")
    return step


def threshold(pb,tb,p,t):
    """Positive integer calls satisfying p + n*t <= pb + n*tb."""
    a,b = p-pb,tb-t
    if b>0:
        return "from_"+str(max(1,ceil(a/b)))
    if b==0:
        return "all" if a<=0 else "never"
    return "until_"+str(floor(a/b)) if a<=b else "never"


def pruning(trials,data,device,output):
    lookup = {(tuple(row["spec"]),row["seed"]):row for row in trials}
    check(len(lookup)==15 and len(data["pruning"])==30,"input count")
    seen = set()
    for row in data["pruning"]:
        spec,seed,n = tuple(row["spec"]),row["seed"],row["calls"]
        ref = lookup[spec,seed]
        check(row["digest"]==ref["digest"] and len(row["pairs"])==3,"prune inputs")
        seen.add((spec,seed,n))
        baseline = ref["stats"]["once" if n==1 else "predict"]
        original, = baseline["attempts"]
        for pair in row["pairs"]:
            a,b = pair["predict"],pair["bounded"]
            check(a["keys"]==b["keys"]==original["keys"] and isclose(a["ns"],original["ns"])
                  and a["ns"]==b["ns"] and a["candidates"]==original["candidates"],"pruned optimum")
            for key in ("validation","heldout"):
                check(a[key]==b[key] and max(a[key])<1.e-4,"pruning error")
            counted = 0
            check(len(b["proofs"])==2,"missing proof")
            for item,(q,choices),rank in zip(b["proofs"],table_for(original,data["model"]),baseline["ranks"]):
                i = item["region"]
                m,k,_,d,_,_ = spec
                shape = Shape(m,k if i==0 else q*d,q,d,q,0,0)
                full = [c for c in choices if c.mask==2**q-1]
                cost = min(c.cost(n) for c in full)
                bound = split_floor(shape,rank,data["model"],n)
                split = solve([(q,[c for c in choices if c.mask!=2**q-1])],n)
                check(isclose(item["floor"],bound) and isclose(item["whole"],cost)
                      and item["pruned"]==proven(cost,bound) and bound<=split.ns+1.e-6,"invalid bound")
                counted += len(full if item["pruned"] else choices)
            check(counted==b["candidates"],"pruning count")
        def ratio(key):
            return median(pair["predict"][key]/pair["bounded"][key] for pair in row["pairs"])
        output.append([device,*spec,seed,n,a["candidates"],b["candidates"],
                       *[median(pair[k]["total_ns"] for pair in row["pairs"]) for k in ("predict","bounded")],
                       f'{ratio("enumerate_ns"):.6f}',f'{ratio("total_ns"):.6f}'])
    check(len(seen)==30 and {k[-1] for k in seen}=={1,10000},"prune coverage")
    for n in (1,10000):
        sub = [a for a in output if a[0]==device and a[8]==n]
        print(device,n,"pruning enumeration/total",round(geo(float(a[-2]) for a in sub),4),
              round(geo(float(a[-1]) for a in sub),4))


def report(data,device,training,summary,costs):
    model = data["model"]
    stress = data["stress"]
    first,last = stress["attempts"]
    check(max(first["errors"])==2.**-12 and last["method"]=="independent","cancellation")
    replay(stress,model)
    records = data["trial"]
    check([r["seed"] for r in records]==list(SEEDS)*5,"graph seeds")
    for r in records:
        times(r,30,METHODS)
        m,k,q,d,r1,r2 = r["spec"]
        check((m,k) not in training,"first stage overlap")
        # The second stage of one residual graph shares (256,96) with
        # calibration, but q,d differ. Only the separate holdout is disjoint.
        if (m,q*d) in training:
            check(all(a["shape"][:4]!=[m,q*d,q,d] for a in data["training"]),"full signature overlap")
        for key in METHODS:
            stats = r["stats"][key]
            step = replay(stats,model,r["infeasible"])
            check(len(stats["attempts"])==1 and stats["calls"]==(1 if key=="once" else 10000),"trial")
            check(stats["ranks"]==([None,None] if key=="independent" else [r1,r2]),"rank")
            if key=="cap":
                check(stats["managed_bytes"]==stats["budget"],"minimum payload")
            if key in ("independent","predict","once","cap"):
                for i in (0,1):
                    masks = {mask for name,mask,_ in step["specs"] if int(name.split("-")[0])==i}
                    check(masks==set(range(1,1<<q)),"all subsets")
                if key=="independent":
                    check(all(s[2]==s[4] for _,_,s in step["specs"]),"independent width")
            parts = [stats["analysis_ref_ns"],stats["certificate_ns"]]+[
                step[c+"_ns"] for c in ("enumerate","solve","pack","lower","validate")]
            check(sum(parts)<=stats["total_ns"] and min(parts)>0,"preparation accounting")
            costs.append([device,*r["spec"],r["seed"],key,*parts,stats["total_ns"],step["candidates"],
                          stats["activation"],step["bank"],step["arena"],stats["managed_bytes"],
                          median(r["forward"][key][5:]),"|".join(step["keys"])])
    ratios = []
    for i in range(0,15,3):
        group = records[i:i+3]
        spec = group[0]["spec"]
        t,p,storage,keys = {},{},{},{}
        for key in METHODS:
            t[key] = median(median(r["forward"][key][5:]) for r in group)
            p[key] = median(r["stats"][key]["total_ns"] for r in group)
            storage[key] = group[0]["stats"][key]["managed_bytes"]
            keys[key] = group[0]["stats"][key]["attempts"][0]["keys"]
            check(all(r["spec"]==spec and r["stats"][key]["attempts"][0]["keys"]==keys[key]
                      for r in group),"stable choice")
        a,b = "independent","predict"
        same = keys[a]==keys[b]
        ratios.append([t[h]/t[b] for h in (a,"rank","whole")])
        summary.append([device,*spec,*[t[h] for h in METHODS],f"{t[a]/t[b]:.6f}",int(same),
                        int(keys[b]==keys["whole"]),int(keys[b]!=keys["once"]),
                        storage[b],storage["cap"],p[a],p[b],
                        "same_plan" if same else threshold(p[a],t[a],p[b],t[b]),
                        *[p[h]+n*t[h] for n in (1,10000) for h in (a,b)]])
    print(device,"independent, rank, whole vs predicted",*[round(geo(xs),5) for xs in zip(*ratios)],
          "max error",max(max(pair) for r in records for k in ("pre","post") for pair in r[k].values()))



def confirmation(data,device,output):
    a,b = "independent_bounded","bounded"
    controls = {tuple(r["spec"]):r for r in data["trial"]}
    new = data["confirm"]
    model = data["model"]
    seen = set()
    for row in new:
        times(row,46,(a,b))
        spec,n = tuple(row["spec"]),row["calls"]
        seen.add((spec,row["seed"],n))
        matched = controls[spec]["stats"]
        for k,control in ((a,"independent"),(b,"predict")):
            stats = row["stats"][k]
            check(stats["calls"]==n and stats["policy"]==k,"policy")
            step = replay(stats,model)
            check(len(row["compile_ns"][k])==4 and min(row["compile_ns"][k])>0 and
                  row["compile_ns"][k][-1]==stats["total_ns"],"balanced compilation")
            table = table_for(matched[control]["attempts"][0],model)
            full = solve(table,n)
            check(isclose(full.ns,step["ns"]) and list(full.keys)==step["keys"],"paired exact cover")
            if k==a:
                check(all(s[2]==s[4] for _,_,s in step["specs"]),"weakened direct control")
    check(len(seen)==len(new)==50 and {k[1] for k in seen}=={37007,37013,37021,37039,37049},
          "confirmation seeds")
    for n in (1,10000):
        gains,totals = [],[]
        for spec in controls:
            group = [r for r in new if tuple(r["spec"])==spec and r["calls"]==n]
            check(len(group)==5,"missing confirmation")
            def plan(r,k):
                return r["stats"][k]["attempts"][0]["keys"]
            same = plan(group[0],a)==plan(group[0],b)
            times_by = {}
            for k in (a,b):
                check(all(plan(r,k)==plan(group[0],k) for r in group),"unstable plan")
                times_by[k] = [(median(r["compile_ns"][k]),median(r["forward"][k][6:])) for r in group]
            ratios = [x[1]/y[1] for x,y in zip(times_by[a],times_by[b])]
            cumulative = [(x[0]+n*x[1])/(y[0]+n*y[1]) for x,y in zip(times_by[a],times_by[b])]
            gains.append(median(ratios))
            totals.append(median(cumulative))
            pa,ta = map(median,zip(*times_by[a]))
            pb,tb = map(median,zip(*times_by[b]))
            # Paired deltas keep the same direction as the paired speedup.
            extra = median(y[0]-x[0] for x,y in zip(times_by[a],times_by[b]))
            saved = median(x[1]-y[1] for x,y in zip(times_by[a],times_by[b]))
            output.append([device,*spec,n,int(same),pa,pb,ta,tb,extra,saved,*[f"{v:.6f}" for v in
                          (min(ratios),median(ratios),max(ratios),median(cumulative))],
                          sum(v>1 for v in ratios),"same_plan" if same else threshold(0,saved,extra,0)])
        print(device,n,"confirmed paired forward/cumulative",round(geo(gains),5),round(geo(totals),5))


def main(source):
    tables = {
        "graph-confirm":("device m k q d r1 r2 calls same_plan independent_p_ns bounded_p_ns independent_t_ns "
                         "bounded_t_ns extra_p_ns saved_t_ns min_gain paired_gain max_gain cumulative_gain wins break_even",[]),
        "graph-holdout":("device m k q d w plan fastest predicted_ns actual_ns best_ns ratio",[]),
        "graph-trial":("device m k q d r1 r2 independent_ns rank_ns whole_ns predict_ns once_ns cap_ns "
                       "gain same_plan whole_equal horizon_changed bytes minimum_bytes independent_p_ns predict_p_ns "
                       "break_even independent_1_ns predict_1_ns independent_10000_ns predict_10000_ns",[]),
        "graph-cost":("device m k q d r1 r2 seed method analysis_ref_ns certificate_ns enumerate_ns solve_ns "
                      "pack_ns lower_ns validate_ns total_ns candidates activation bank arena managed forward_ns plan",[]),
        "graph-prune":("device m k q d r1 r2 seed calls candidates retained full_ns bounded_ns enumeration_gain total_gain",[])}
    raw = {}
    for device in ("m4","linux"):
        raw[device] = data = archive(source,device)
        training = calibration(data,device,tables["graph-holdout"][1])
        report(data,device,training,tables["graph-trial"][1],tables["graph-cost"][1])
        pruning(data["trial"],data,device,tables["graph-prune"][1])
        confirmation(data,device,tables["graph-confirm"][1])
    for part in ("training","test","trial","pruning","confirm"):
        def inputs(d):
            return [(v.get("shape",v.get("spec")),v["seed"],v["digest"]) for v in raw[d][part]]
        check(inputs("m4")==inputs("linux"),part+" unmatched inputs")
    for part in ("graph","trial","prune","confirm"):
        def sources(d):
            return {k:v for k,v in raw[d]["manifest"][part].items() if not k.startswith("graph/")}
        check(sources("m4")==sources("linux"),"unmatched sources")
    for name,(columns,rows) in tables.items():
        buf = io.StringIO()
        writer = csv.writer(buf,lineterminator="\n")
        writer.writerow(columns.split())
        check(all(len(r)==len(columns.split()) for r in rows),"schema")
        writer.writerows(rows)
        target = DEST/(name+".csv")
        if source:
            target.write_bytes(buf.getvalue().encode())
        else:
            check(target.read_text()==buf.getvalue(),name)
    if source:
        for device,data in raw.items():
            blob = json.dumps(data,allow_nan=False,separators=(",",":")).encode()
            (DEST/f"graph-{device}.json.gz").write_bytes(gzip.compress(blob,mtime=0))


if __name__=="__main__":
    if len(sys.argv)>2:
        raise SystemExit("optional path to paired raw results")
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
