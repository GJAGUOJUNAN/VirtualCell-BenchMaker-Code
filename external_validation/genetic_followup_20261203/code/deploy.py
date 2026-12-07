"""Deploy only explicitly named files into the new follow-up root."""
import argparse
from common import ROOT, REMOTE, connect, execute


def main():
    parser=argparse.ArgumentParser();parser.add_argument('files',nargs='*');parser.add_argument('--command');args=parser.parse_args()
    client=connect();sftp=client.open_sftp();sftp.get_channel().settimeout(30)
    try:
        try:sftp.stat(REMOTE)
        except FileNotFoundError:sftp.mkdir(REMOTE)
        for name in args.files:
            source=(ROOT/name).resolve();relative=source.relative_to(ROOT.resolve());parent=REMOTE
            for part in relative.parts[:-1]:
                parent+='/'+part
                try:sftp.stat(parent)
                except FileNotFoundError:sftp.mkdir(parent)
            target=REMOTE+'/'+relative.as_posix()
            with sftp.open(target+'.uploading','wb') as handle:
                handle.set_pipelined(False);handle.write(source.read_bytes())
            sftp.posix_rename(target+'.uploading',target);print('Uploaded '+name,flush=True)
        if args.command:print(execute(client,args.command),flush=True)
    finally:sftp.close();client.close()


if __name__=='__main__':main()
