import sys
sys.path.insert(0,sys.argv[1])
import recover_verdict_syntax as recovery
import semantic_global_v2 as global_api
# Use the same file pacing lock as all active semantic requests.
recovery.semantic.call=global_api.call
try:
 recovery.recover(sys.argv[2])
except Exception as exc:
 recovery.write(recovery.HERE/'verdict_syntax_recovery'/(sys.argv[2]+'.json'),dict(phase='failed',error=repr(exc),at=recovery.time.time()))
 raise
