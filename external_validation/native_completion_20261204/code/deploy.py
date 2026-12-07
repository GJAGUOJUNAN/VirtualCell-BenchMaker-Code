"""Copy explicitly requested new-root files only; no historical writes."""
import argparse
from common import ROOT,REMOTE,connect,execute

def main():
    ap=argparse.ArgumentParser();ap.add_argument('files',nargs='*');ap.add_argument('--command');a=ap.parse_args();c=connect();s=c.open_sftp();s.get_channel().settimeout(40)
    try:
        try:s.stat(REMOTE)
        except FileNotFoundError:s.mkdir(REMOTE)
        for name in a.files:
            source=(ROOT/name).resolve();relative=source.relative_to(ROOT.resolve());parent=REMOTE
            for part in relative.parts[:-1]:
                parent+='/'+part
                try:s.stat(parent)
                except FileNotFoundError:s.mkdir(parent)
            target=REMOTE+'/'+relative.as_posix()
            with s.open(target+'.uploading','wb') as f:f.write(source.read_bytes())
            s.posix_rename(target+'.uploading',target)
        if a.command:print(execute(c,a.command),flush=True)
        print('Deployed',len(a.files),'new-root files',flush=True)
    finally:s.close();c.close()

if __name__=='__main__':main()
