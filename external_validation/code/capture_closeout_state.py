"""Read final isolated runtime state; no server mutations and no process termination."""
from datetime import datetime, timezone
import json
import shlex
from complete_tcdd_ranges import ROOT, REMOTE, connect, execute


def main():
    client = connect()
    program = '''
import json, os
from pathlib import Path
root = ROOT_LITERAL
active = []
for directory in Path('/proc').iterdir():
    if not directory.name.isdigit() or int(directory.name) == os.getpid():
        continue
    try:
        argv = (directory/'cmdline').read_bytes().decode(errors='replace').strip('\\0').split('\\0')
    except (OSError, ProcessLookupError):
        continue
    if not argv or not Path(argv[0]).name.startswith('python'):
        continue
    scripts = [a for a in argv[1:] if a.startswith(root+'/') and a.endswith('.py')]
    if scripts:
        active.append(dict(pid=int(directory.name), scripts=scripts))
known_qwen = {str(pid):Path(f'/proc/{pid}').exists() for pid in [171229,171230,171231,171232]}
pipeline = json.loads((Path(root)/'fergusson_crisp_pipeline_status.json').read_text())
fits = json.loads((Path(root)/'fergusson_crisp_run_status.json').read_text())
print(json.dumps(dict(active_external_python_scripts=active, known_original_qwen_pids_exist=known_qwen,
                     final_pipeline_status=pipeline['status'], final_model_status=fits['status'],
                     completed_crisp_fits=len(fits['completed']), server_mutations=False,
                     scope='Only Python scripts explicitly beneath the new external-validation root; not an audit of old frozen jobs or overall machine health')))
'''.replace('ROOT_LITERAL', repr(REMOTE))
    try:
        receipt = json.loads(execute(client, 'python3 -c ' + shlex.quote(program)))
        assert receipt['final_pipeline_status'] == 'COMPLETE'
        assert receipt['final_model_status'] == 'SCORED' and receipt['completed_crisp_fits'] == 9
        assert not receipt['active_external_python_scripts']
        receipt['observed_utc'] = datetime.now(timezone.utc).isoformat()
        (ROOT / 'sources/runtime/final_runtime_state.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(receipt))
    finally:
        client.close()


if __name__ == '__main__':
    main()
