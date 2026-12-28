"""Install pinned conda-forge binaries in a disposable Windows CPython 3.12 venv."""
import sys, hashlib, tarfile, zipfile, urllib.request
from pathlib import Path
import zstandard

if sys.platform!='win32' or sys.version_info[:2]!=(3,12) or sys.prefix==sys.base_prefix:
    raise SystemExit("Use the Windows x64 Python 3.12 project venv")
deps=[
('bullet','pybullet-3.25-np2py312h0629aa4_6','fc16e22993f54ebd9165653865adf23cb1095768c780241c1b1075dbbf7b327b'),
('bullet-cpp','bullet-cpp-3.25-he7359fe_6','2b3d104e62e4e1d93dd3ff5fa9e341d7134a08d53037960885eaf804d0b21e62'),
('z','libzlib-1.3.1-h2466b09_2','ba945c6493449bed0e6e29883c4943817f7c79cbff52b83360f7b341277c6402')]
folder=Path(sys.prefix)/'Lib/site-packages'
for key,name,digest in deps:
    src=Path(sys.prefix)/(key+'.conda')
    if not src.exists():
        urllib.request.urlretrieve('https://conda.anaconda.org/conda-forge/win-64/'+name+'.conda',src)
    if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:
        raise ValueError(name)
    with zipfile.ZipFile(src) as z:
        with z.open(next(f for f in z.namelist() if f.startswith('pkg-'))) as part:
            with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(part),mode='r|') as tar:
                for member in tar:
                    if member.isfile() and member.name.endswith(('.pyd','.dll')):
                        dst=folder/Path(member.name).name
                        payload=tar.extractfile(member).read()
                        if dst.exists() and dst.read_bytes()!=payload:
                            raise FileExistsError(dst)
                        dst.write_bytes(payload)
                        print(dst.name)
import pybullet
print('PyBullet API',pybullet.getAPIVersion())
