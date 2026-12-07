"""Adopt running fits, then fill idle authorized devices with remaining seeds.

The optional handoff stops this project's dispatcher only. Every native trainer
has its own session and retains its original process, weights, timer and log.
"""
from datetime import datetime,timezone
import argparse,fcntl,json,os,shlex,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')
MODELS=['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM'];CARDS=[0,4,6,7]
CPU_ENV={'GEARS':'vc_gears','PerturbNet':'vc_perturbnet'}

def now():return datetime.now(timezone.utc)
def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)
def process(pid):
    try:
        folder=Path('/proc',str(pid));stat=folder.joinpath('stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,state=stat[0],start_ticks=stat[19],args=folder.joinpath('cmdline').read_bytes().decode().split('\0'))
    except OSError:return None
def owned_trainers():
    rows=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        p=process(int(path.name))
        if p and p['state']!='Z' and any(s.startswith(str(ROOT/'work')+'/') and s.endswith('/code/native_external.py') for s in p['args']):rows.append(p)
    return rows

def main():
    assert ROOT==Path('/data/gja/virtual_cell_genetic_followup_20261203')
    ap=argparse.ArgumentParser();ap.add_argument('--handoff-pid',type=int);args=ap.parse_args()
    lock=(ROOT/'protocol/native_dynamic.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.handoff_pid:
        old=process(args.handoff_pid);expected=str(ROOT/'code/run_native_models.py')
        assert old and expected in old['args'] and old['state']!='Z','Only the exact owned dispatcher may be stopped'
        before=owned_trainers();oldstatus=ROOT/'sources/native_dispatch_status.json'
        if oldstatus.exists():write(ROOT/'sources/native_dispatch_v1_at_handoff.json',json.loads(oldstatus.read_text()))
        os.kill(args.handoff_pid,signal.SIGTERM) # Never killpg; trainers own separate sessions.
        for _ in range(50):
            p=process(args.handoff_pid)
            if p is None or p['state']=='Z':break
            time.sleep(.1)
        else:raise RuntimeError('Dispatcher did not exit; no forced termination')
        receipt=[]
        for p in before:
            after=process(p['pid']);receipt.append(dict(pid=p['pid'],start_ticks=p['start_ticks'],same_native_process_alive=bool(after and after['start_ticks']==p['start_ticks'] and after['state']!='Z'),trainer_signal_sent=False))
        write(ROOT/'sources/dynamic_handoff_receipt.json',dict(dispatcher_pid=args.handoff_pid,dispatcher_signal='SIGTERM',native_trainers=receipt,native_signals_sent=0,model_files_changed=False,utc=now().isoformat()))
    # Exclusive dispatcher lease is released only after the old process exits.
    master=(ROOT/'protocol/native_dispatch.lock').open('a');fcntl.flock(master,fcntl.LOCK_EX|fcntl.LOCK_NB)
    design=json.loads((ROOT/'protocol/inherited_design.json').read_text());panel=json.loads((ROOT/'sources/Panel_Inventory.json').read_text())[0]
    jobs=[];active={};cardlocks={};handles={};live=owned_trainers()
    for model in MODELS:
        backend='cpu' if model in CPU_ENV else 'npu';candidate=design['inherited_configurations'][model]['candidate']
        work=ROOT/'work'/(model+'_'+backend);outroot=work/'runs/budget'/(panel['dataset']+'_'+model)
        if backend=='npu':
            probes=list(outroot.glob('hpo_c'+str(candidate)+'_s44089*/backend_parity.json'));assert len(probes)==1
            assert 'PASS' in json.loads(probes[0].read_text())['status']
        for seed in design['seeds']:
            log=ROOT/'logs'/(model+'_'+backend+'_'+str(seed)+'.log');launch=log.with_suffix('.launch.json');result=log.with_suffix('.result.json')
            # Cover the narrow handoff interval between Popen and its launcher
            # receipt. The existing log must belong to the exact live native CLI.
            if not launch.exists():
                found=[p for p in live if str(work/'code/native_external.py') in p['args'] and '--seed' in p['args'] and p['args'][p['args'].index('--seed')+1]==str(seed)]
                if found:
                    assert len(found)==1 and log.exists();p=found[0];assert p['args'][p['args'].index('--phase')+1]=='repeat'
                    boot=int(next(s.split()[1] for s in Path('/proc/stat').read_text().splitlines() if s.startswith('btime ')))
                    began=datetime.fromtimestamp(boot+int(p['start_ticks'])/os.sysconf('SC_CLK_TCK'),timezone.utc).isoformat()
                    card=int(p['args'][p['args'].index('--card')+1]) if '--card' in p['args'] and backend=='npu' else None
                    write(launch,dict(pid=p['pid'],started_utc=began,card=card,source='Exact live native CLI and proc_start_ticks; original launcher receipt interrupted',proc_start_ticks=p['start_ticks']))
            job=dict(model=model,backend=backend,seed=seed,candidate=candidate,work=str(work),log=str(log),status='PENDING')
            pattern='repeat_c'+str(candidate)+'_s'+str(seed)+'*'
            fits=list(outroot.glob(pattern+'/fit.json'))
            if result.exists():
                saved=json.loads(result.read_text());job.update(status='COMPLETE' if saved['status'] in ['COMPLETE','ALREADY_COMPLETE'] and len(fits)==1 else 'REVIEW_REQUIRED',result=saved)
            elif launch.exists():
                data=json.loads(launch.read_text());p=process(data['pid'])
                expected=str(work/'code/native_external.py')
                if p and p['state']!='Z' and expected in p['args'] and '--seed' in p['args'] and p['args'][p['args'].index('--seed')+1]==str(seed):
                    job.update(status='RUNNING',pid=p['pid'],proc_start_ticks=p['start_ticks'],card=data['card'],started_utc=data['started_utc'],adopted=True);active[p['pid']]=job
                elif len(fits)==1:job.update(status='COMPLETE',adopted_completed=True)
                else:job.update(status='REVIEW_REQUIRED',reason='Existing launch ended without completed fit; never silently retry')
            elif fits:raise AssertionError('Unreceipted fit')
            jobs.append(job)
    def reserve(card):
        assert card in CARDS and card not in cardlocks
        handle=(ROOT/'protocol'/('external_npu_'+str(card)+'.lock')).open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);cardlocks[card]=handle
    for job in active.values():
        if job['backend']=='npu':reserve(job['card'])
    state=dict(status='RUNNING_NATIVE_EXTERNAL_VALIDATION',version=2,pid=os.getpid(),started_utc=now().isoformat(),models=MODELS,
               seeds=design['seeds'],allowed_cards=CARDS,finished=[],errors=[],jobs=jobs,native_training_processes_restarted=0,
               original_queues_started=False,wall_exit_observation_interval_seconds=1)
    def save():
        state['finished']=[dict(model=m,status='COMPLETE') for m in MODELS if all(j['status']=='COMPLETE' for j in jobs if j['model']==m)]
        state['running_jobs']=len(active);state['pending_jobs']=sum(j['status']=='PENDING' for j in jobs)
        write(ROOT/'sources/native_dispatch_status.json',state)
    def launch(job,card=None):
        work=Path(job['work']);script=work/'code/native_external.py';executable=ENV/('vc_state_ascend' if job['backend']=='npu' else CPU_ENV[job['model']])/'bin/python'
        command=[str(executable),str(script),'--dataset',panel['dataset'],'--board','budget','--phase','repeat','--candidate',str(job['candidate']),'--seed',str(job['seed'])]
        if card is not None:command+=['--card',str(card)];reserve(card)
        log=Path(job['log']);assert not log.exists(),'Never launch duplicate native fits'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8',NUMEXPR_NUM_THREADS='8',PYTHONUNBUFFERED='1')
        if job['backend']=='npu':
            env['PYTHONPATH']=str(ROOT/'runtime/npu_deps')+os.pathsep+env.get('PYTHONPATH','');cmd=['bash','-lc','source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 && exec '+shlex.join(command)]
        else:env['TORCH_DEVICE_BACKEND_AUTOLOAD']='0';cmd=command
        stream=log.open('w');p=subprocess.Popen(cmd,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True);stream.close()
        pinfo=process(p.pid);assert pinfo
        job.update(status='RUNNING',pid=p.pid,proc_start_ticks=pinfo['start_ticks'],card=card,started_utc=now().isoformat(),adopted=False)
        write(log.with_suffix('.launch.json'),dict(model=job['model'],backend=job['backend'],seed=job['seed'],phase='repeat',parity_only=False,card=card,pid=p.pid,proc_start_ticks=pinfo['start_ticks'],started_utc=job['started_utc'],command=command,dispatcher_version=2))
        handles[p.pid]=p;active[p.pid]=job
    save()
    while True:
        for pid,job in list(active.items()):
            pinfo=process(pid);p=handles.get(pid);code=p.poll() if p is not None else None
            if pinfo and pinfo['state']!='Z' and pinfo['start_ticks']==job['proc_start_ticks']:continue
            work=Path(job['work']);outroot=work/'runs/budget'/(panel['dataset']+'_'+job['model']);fits=list(outroot.glob('repeat_c'+str(job['candidate'])+'_s'+str(job['seed'])+'*/fit.json'))
            complete=len(fits)==1 and json.loads((fits[0].parent/'status.json').read_text()).get('status')=='PREDICTION_COMPLETE'
            result=dict(model=job['model'],backend=job['backend'],seed=job['seed'],card=job['card'],exit_code=code,
                wall_seconds=(now()-datetime.fromisoformat(job['started_utc'])).total_seconds(),wall_observation_interval_seconds=1,
                adopted_running_process=job['adopted'],status='COMPLETE' if complete else 'REVIEW_REQUIRED',outputs=list(map(str,fits)),log=job['log'])
            write(Path(job['log']).with_suffix('.result.json'),result);job.update(status=result['status'],result=result)
            if job['card'] is not None:cardlocks.pop(job['card']).close()
            active.pop(pid);handles.pop(pid,None)
        # CPU fits use disjoint canonical eight-core leases inside native code.
        for job in jobs:
            if job['status']!='PENDING' or job['backend']!='cpu':continue
            if sum(j['backend']=='cpu' for j in active.values())>=4:break
            launch(job)
        for card in CARDS:
            if card in cardlocks:continue
            priority={'scDFM':0,'Squidiff':1,'State':2,'GPerturb':3}
            pending=sorted([j for j in jobs if j['status']=='PENDING' and j['backend']=='npu'],key=lambda j:(priority[j['model']],j['seed']))
            if pending:launch(pending[0],card)
        save()
        if not active and not any(j['status']=='PENDING' for j in jobs):break
        time.sleep(1)
    state.update(status='NATIVE_QUEUE_FINISHED_REVIEW_RESULTS',completed_utc=now().isoformat());save();print(json.dumps(state),flush=True)

if __name__=='__main__':main()
