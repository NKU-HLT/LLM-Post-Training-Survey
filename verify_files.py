"""Portable integrity check for a transferred source tree, using only the standard library."""
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def verify(root=ROOT):
    files=set()
    for line in (root/'MANIFEST.sha256').read_text(encoding='utf8').splitlines():
        digest,name=line.split('  ',1)
        path=root/name
        if (path.is_symlink() or not path.resolve().is_relative_to(root) or
            not path.is_file() or name in files or hashlib.sha256(path.read_bytes()).hexdigest()!=digest):
            raise ValueError('Missing, changed or duplicate file: '+name)
        files.add(name)
    extras=[str(x.relative_to(root)) for x in root.rglob('*') if x.is_file()
            and x.relative_to(root).parts[0] not in {'reproduced','.git','.venv','venv'}
            and '__pycache__' not in x.relative_to(root).parts and x.name!='.DS_Store'
            and str(x.relative_to(root)) not in files|{'MANIFEST.sha256'}]
    if extras:
        print('Unlisted files, exclude before transfer:',extras)
    print('PASS',len(files),'maintained files. Generated outputs excluded.')


if __name__=='__main__':
    verify()
