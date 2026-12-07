"""Render supplemental figures from existing frozen data, one process per figure."""
import argparse,json,subprocess,sys
from pathlib import Path
import supplement_visual_style as v

ROOT=Path(__file__).resolve().parent
DATASETS=['D029','D036','D045','D007','D012','D015','D048','D054','D008','D027','D046','D059','D065','D055','D060']
def render(n):
    final=n
    if n>=28:
        from merged_resources import render_group
        render_group(n);return
    n=v.ORDER[n-1];v.OUTPUT_NUMBER=final
    if 24<=n<=31:
        import external_details as m
        v.install(m,n);m.VISUAL_REFRESH=True;m.main(n);return
    if 35<=n<=40:
        import extended_support as m
        v.install(m,n);v.install(m.compare,n);v.install(m.priority,n);m.main(n);return
    if n in [41,42,43]:
        import main_seven as m
        import main_comparisons as compare
        v.install(m,n);v.install(compare,n)
        previous=m.save;old=compare.save
        def exporter(fig,number,slug,title,claim,caption,panels,main=True):v.save(fig,n,slug,title,claim,caption,panels,False)
        m.save=exporter;compare.save=exporter
        try:
            if n==41:m.fig5()
            elif n==42:compare.legacy_main(4)
            else:m.fig3()
        finally:m.save=previous;compare.save=old
        return
    import supporting as m
    import main_priority as biology
    v.install(m,n);v.install(biology,n)
    if n==1:m.baseline_support()
    elif n==2:m.direction_support()
    elif n==3:m.memory_support()
    elif 4<=n<=18:m.resource_atlas(DATASETS[n-4])
    elif n==19:m.frontier_support()
    elif 20<=n<=23:m.seed_support('ABCD'[n-20])
    elif n==32:m.biological_support(32)
    elif n==33:m.biological_support(33)
    elif n==34:m.change_agreement()
    else:raise ValueError(n)
def main():
    p=argparse.ArgumentParser();p.add_argument('numbers',nargs='*',type=int);p.add_argument('--single',type=int);a=p.parse_args()
    if a.single is not None:render(a.single);return
    for n in (a.numbers or range(1,33)):
        out=subprocess.run([sys.executable,str(__file__),'--single',str(n)],capture_output=True,text=True,encoding='utf-8',errors='replace')
        for line in out.stdout.splitlines():
            if line.startswith('Rendered'):print(line,flush=True)
        if out.returncode:
            print(out.stdout[-1500:],flush=True);print(out.stderr[-5000:],flush=True);raise SystemExit(out.returncode)
if __name__=='__main__':main()
