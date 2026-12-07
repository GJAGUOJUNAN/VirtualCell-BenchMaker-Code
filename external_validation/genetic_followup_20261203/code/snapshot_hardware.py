"""Read-only pre-fit resource receipt, no control of unrelated processes."""
import json,os,platform,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    result=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=30)
    (ROOT/'sources/hardware_npu_smi.txt').write_text(result.stdout+result.stderr)
    receipt=dict(unix_time=time.time(),hostname=platform.node(),platform=platform.platform(),available_cpu_affinity=sorted(os.sched_getaffinity(0)),
                 allowed_npu_cards=[0,4,6,7],npu_smi_exit=result.returncode,reserved_Qwen_cards=[1,2,3,5],
                 unrelated_Qwen_processes_present={str(pid):Path('/proc',str(pid)).exists() for pid in [171229,171230,171231,171232]},unrelated_processes_modified=False)
    (ROOT/'sources/hardware_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
