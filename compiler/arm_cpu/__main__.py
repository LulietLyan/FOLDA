"""Lower a graph or operator suite to a native source include."""
import argparse
import json
from pathlib import Path
from .driver import compile
from .lowering import SwiGLU


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    graph=json.loads(args.graph.read_text())
    if "operators" in graph:
        from folda.operators import generate
        if "functions" in graph or "switches" in graph:
            raise ValueError("Use one graph format per compilation")
        return generate(graph,args.out)
    entries=graph['functions']
    if not entries or len({v['name'] for v in entries})!=len(entries):
        raise ValueError('Expected distinct named functions')
    results=[compile(SwiGLU(v['name'],graph['width'],graph['hidden']),
                     options=v['options']) for v in entries]
    if graph.get("switches"):
        from .switch import dispatch
        by_name={meta["name"]:meta for _,meta in results}
        names=set(by_name)
        for rule in graph["switches"]:
            if rule["name"] in names:
                raise ValueError("Duplicate dispatch name")
            names.add(rule["name"])
            results.append(dispatch(rule["name"],by_name[rule["one"]],by_name[rule["many"]]))
    args.out.mkdir(exist_ok=True,parents=True)
    code='\n'.join(body for body,_ in results)
    code+='\nstatic const Entry entries[]={\n'
    for _,meta in results:
        name=meta['name']
        prepare=meta.get("prepare","nullptr")
        if meta["projection"]=="joined" and "prepare" not in meta:
            prepare=f'prepare_join<{meta["width"]},{meta["hidden"]},0>'
        size=meta.get("weight_floats",2*meta['width']*meta['hidden'] if meta['projection'] in ("joined","repack") else 0)
        stride=meta.get("x_stride",0)
        down=meta.get("prepare_down","nullptr")
        code+=f'    {{"{name}",kernel_{name},{prepare},{size},{stride},{down}}},\n'
    code+='};\n'
    (args.out/'functions.inc').write_text(code)
    (args.out/'metadata.json').write_text(json.dumps([m for _,m in results],indent=2)+'\n')


if __name__=='__main__':
    main()
