"""Finalize once generation and bounded judgments are settled; no new API calls."""
from pathlib import Path
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
end=time.time()+24*3600
while time.time()<end:
    p=HERE/'REFRESH_STATUS.json'
    status=json.loads(p.read_text())if p.exists()else{}
    if status.get('status')=='FINAL':
        result=subprocess.run([sys.executable,str(HERE/'finalize.py')])
        if result.returncode:raise SystemExit(result.returncode)
        break
    time.sleep(30)
