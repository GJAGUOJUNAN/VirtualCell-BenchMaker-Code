"""Upload explicitly named external-extension files; optionally execute a command.

Uses the existing verified known-hosts connection and acknowledged 1KiB writes.
No credentials are printed and no original benchmark paths are written.
"""
import argparse
from pathlib import Path
from complete_tcdd_ranges import ROOT, REMOTE, connect, execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='*')
    parser.add_argument('--command')
    args = parser.parse_args()
    client = connect()
    sftp = client.open_sftp()
    sftp.get_channel().settimeout(30)
    try:
        for name in args.files:
            path = (ROOT / name).resolve()
            path.relative_to(ROOT.resolve())
            destination = REMOTE + '/' + path.relative_to(ROOT.resolve()).as_posix()
            parent = REMOTE
            for part in path.relative_to(ROOT.resolve()).parts[:-1]:
                parent += '/' + part
                try:
                    sftp.stat(parent)
                except FileNotFoundError:
                    sftp.mkdir(parent)
            with sftp.open(destination + '.uploading', 'wb') as handle:
                handle.set_pipelined(False)
                handle.write(path.read_bytes())
            sftp.posix_rename(destination + '.uploading', destination)
            print('Uploaded ' + name, flush=True)
        if args.command:
            print(execute(client, args.command), flush=True)
    finally:
        sftp.close()
        client.close()


if __name__ == '__main__':
    main()
