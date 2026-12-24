"""Extract the 39,502 structure files in foundation_efa_validation/configurations.tar.gz.

Files are written at the paths listed in the structure manifests
(foundation_efa_validation/...). Existing identical files are left unchanged.

Usage: python unpack_configurations.py
"""
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
count = 0
with tarfile.open(ROOT/'foundation_efa_validation/configurations.tar.gz', 'r:gz') as tar:
    for member in tar:
        target = (ROOT/member.name).resolve()
        assert member.isfile() and target.is_relative_to(ROOT.resolve()), member.name
        data = tar.extractfile(member).read()
        if target.exists():
            assert target.read_bytes() == data, 'Existing file differs: ' + str(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        count += 1
print('Unpacked', count, 'structure files.')
