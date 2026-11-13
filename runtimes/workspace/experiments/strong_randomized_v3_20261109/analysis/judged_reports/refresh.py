"""Refresh all read-only result tables, figures and their reproducible export."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
plot_python=PROJECT/'.runtime/local-figures/bin/python'
subprocess.run([sys.executable,str(HERE/'build_report.py')],check=True,cwd=PROJECT)
for name in ['coverage','privacy','consistency','by_n']:
    subprocess.run([str(plot_python),str(HERE/f'plot_{name}.py')],check=True,cwd=PROJECT)
for name in ['write_report.py','audit_report.py']:
    subprocess.run([sys.executable,str(HERE/name)],check=True,cwd=PROJECT)
folder=Path(json.loads((HERE/'LATEST.json').read_text())['path'])
hashes={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
(folder/'ARTIFACTS_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
with zipfile.ZipFile(folder/'MiMo_interim_report.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
    for p in folder.rglob('*'):
        if p.is_file() and p.name!='MiMo_interim_report.zip':
            archive.write(p,p.relative_to(folder))
    for p in HERE.glob('*.py'):
        archive.write(p,'scripts/'+p.name)
print('REPORT_READY',folder/'REPORT.md')
