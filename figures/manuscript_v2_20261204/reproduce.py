"""Rebuild the current six main figures from its frozen plotting-input snapshot."""
import argparse,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--finalize-only',action='store_true');ap.add_argument('--render-only',action='store_true');a=ap.parse_args()
    if not a.finalize_only:
        if not (ROOT/'inputs_repository').exists():subprocess.run([sys.executable,str(ROOT/'pack_inputs.py')],check=True)
        commands=[['render_supplements.py']]  # Approved main figures remain unchanged.
        for args in commands:
            print('Rendering stage: '+' '.join(args),flush=True)
            p=subprocess.run([sys.executable,str(ROOT/args[0]),*args[1:]],capture_output=True,text=True)
            print('\n'.join(s for s in p.stdout.splitlines() if s.startswith('Rendered')),flush=True)
            if p.returncode:print(p.stdout[-2500:]);print(p.stderr[-3500:]);raise SystemExit(p.returncode)
    if not a.render_only:subprocess.run([sys.executable,str(ROOT/'finalize.py')],check=True)

if __name__=='__main__':main()
