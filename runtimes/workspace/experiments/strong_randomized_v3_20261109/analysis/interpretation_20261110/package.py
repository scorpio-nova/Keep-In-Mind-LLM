"""Archive the small offline analysis, preserving original evidence separately."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
SNAP = RUN/'analysis/judged_reports/20261110_094332'
source = HERE/'source_snapshot'
source.mkdir(exist_ok=True)
for name in ['DATA.json','PROVENANCE.json','AUDIT.json','overview.csv','matched_scope.csv','by_n_dimension.csv','s0_summary.csv']:
    shutil.copy2(SNAP/name, source/name)
for name in ['FINAL_REPORT.md','FINAL_COMPLETION.json','FINAL_GENERATION_AUDIT.json']:
    shutil.copy2(RUN/'analysis/final'/name, source/name)

files = sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
               and p.suffix != '.zip' and p.name not in ['MANIFEST_SHA256.json','PACKAGE_SHA256.json'])
hashes = {str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest = HERE/'MANIFEST_SHA256.json'
manifest.write_text(json.dumps(dict(files=hashes,scope='Small offline analysis; complete raw evidence archived separately'),indent=2)+'\n')
archive = HERE/'randomized_V3_RESULTS_ANALYSIS_20261110.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files+[manifest]:
        z.write(p,str(Path(HERE.name)/p.relative_to(HERE)))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for rel,h in hashes.items():
        assert hashlib.sha256(z.read(str(Path(HERE.name)/rel))).hexdigest()==h
result = dict(filename=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
              bytes=archive.stat().st_size,entries=len(files)+1,all_entries_read_and_sha256_verified=True)
(HERE/'PACKAGE_SHA256.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
