"""Save the requested nine-hour snapshot even if generation is still running."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import json
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
deadline = datetime.fromisoformat('2026-11-12T08:54:59+08:00').timestamp()
while time.time() < deadline:
    time.sleep(min(30, max(1, deadline - time.time())))
subprocess.run([sys.executable, str(HERE / 'analyze_full.py')], cwd=HERE, check=False)
report = (HERE / 'REPORT.md').read_text()
state = json.loads((HERE / 'STATUS.json').read_text())
recovery_path = HERE / 'SCHEMA_RECOVERY.json'
recovery = json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
issues = (HERE / 'ISSUE_LOG.md').read_text() if (HERE / 'ISSUE_LOG.md').exists() else '无问题清单文件，需核验。'
now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
lines = ['# 九小时结果与问题处理汇总', '', '快照时间：' + now,
         '实验是否全部结算：' + ('已结算，仍需核对最终审计。' if state.get('phase') == 'settled_needs_analysis' else '尚未全部结算；以下为当前真实结果。'),
         '', report, '', issues, '', '## 最新 schema 恢复记录', '', '```json',
         json.dumps(recovery, ensure_ascii=False, indent=2), '```', '',
         '未完成模型与当前阶段：', '', '```json', json.dumps(state.get('workers', {}), ensure_ascii=False, indent=2), '```', '',
         '所有局部续写均为固定原始历史对照；每模型4个S0。未完成/失败不补零、不写成完整在线轨迹。']
(HERE / 'NINE_HOUR_SUMMARY.md').write_text('\n'.join(lines) + '\n')
(HERE / 'NINE_HOUR_SNAPSHOT.json').write_text(json.dumps(dict(at=now, status=state, schema_recovery=recovery), ensure_ascii=False, indent=2))
