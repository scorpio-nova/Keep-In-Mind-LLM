"""Recompute explicitly partial Sol metrics while authorized SSH is unavailable.

Semantic decisions are frozen before reading response data for this analysis.
The final orphan-candidate revision's stale raw stays as evidence but is excluded
until remote rendered-prompt/raw provenance has been verified.
"""
import hashlib,json
from datetime import datetime
from zoneinfo import ZoneInfo
import analyze_full
from core import write
from sol_review import HERE,ROOT


def main():
    view=ROOT/'analysis_local_snapshot';view.mkdir(exist_ok=True)
    for name,target in [('manifest.json',ROOT/'manifest.json'),('STATUS.json',ROOT/'STATUS.json'),('inputs',HERE/'inputs'),('cleaned',ROOT/'cleaned')]:
        p=view/name
        if not p.exists():p.symlink_to(target,target_is_directory=target.is_dir())
    remote=view/'remote/eight_a800';clean=remote/'continuations/clean';clean.mkdir(parents=True,exist_ok=True)
    for name,target in [('continuations/full',ROOT/'remote/eight_a800/continuations/full'),('gates',ROOT/'remote/eight_a800/gates')]:
        p=remote/name
        if not p.exists():p.symlink_to(target,target_is_directory=True)
    stale='nemotron-nano-9b__1d_n4_en_free_shared_objects__random_04__turn0'
    verified=ROOT/'semantic_revisions/final_orphan_candidate_v2/GENERATION_VERIFICATION.json'
    exclusions=[] if verified.exists() and json.loads(verified.read_text()).get('phase')=='revised_raw_collected_and_rendered_prompt_verified' else [stale]
    hashes={}
    for p in clean.glob('*.json'):p.unlink()
    for p in (ROOT/'remote/eight_a800/continuations/clean').glob('*.json'):
        if p.stem in exclusions:continue
        (clean/p.name).symlink_to(p);hashes[p.stem]=hashlib.sha256(p.read_bytes()).hexdigest()
    analyze_full.HERE=view;analyze_full.main();res=json.loads((view/'RESULTS.json').read_text());at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    res.update(phase='review_complete_remote_connection_refused_generation_unverified',at_iso=at,method_version='sol-direct-edit-self-review-v1',same_assistant_self_review=True,independent_audit=False,source_cohort=169,reviewed=169,pending_review=0,new_MiMo_calls=0,excluded_stale_clean_ids=exclusions,cached_clean_sha256=hashes,remote_connection='Authorized30854 refused connection; current remote GPU/worker/lock state unknown',caveats=['Same assistant editing and self-review; not independent audit or fresh blind validation.','All169 selected prior failures remain denominator; selected cohort cannot estimate whole-population success.','Fixed original-history prefix label changes; not online multi-turn consistency or objective accuracy.','Four source S0 per model; contexts and branches are dependent.','Invalid model output remains an outcome; no relaxed parser or repeat greedy to improve scores.','Remote snapshot stale; all outputs, latest remote SHA backup and resource release unverified.'])
    write(ROOT/'RESULTS.json',res)
    lines=['# Sol版本：169条同助手自审完成，GPU收尾受连接故障阻塞','',f'本地结算时间：{at}。','同一Sol助手编辑并自审，independent_audit=false；原MiMo失败、请求、熔断和九小时报告均保留。','169/169条逐行语义判断及保留文本复查完成；全部删改可由原输入和逐ID注释重建，原版169份SHA与冻结manifest未变。','授权主机10.220.5.107:30854拒绝SSH连接；以下仅为已采回本地缓存，不代表远端最新状态。',f'尚有{len(exclusions)}份最终语义修订的旧CLEAN保留但排除计分，等待新版输入和续写核验。','', '|模型|冻结失败子集|Sol自审接受|FULL已回/无效|CLEAN当前版本已回/无效|可评分配对|标签变化/关系|','|---|---:|---:|---:|---:|---:|---:|']
    totals={}
    for row in res['summaries']:
        c=row['counts'];lines.append(f"|{row['model']}|{row['frozen_contexts']}|{c.get('edit_passed',0)}|{c.get('full_returned',0)}/{c.get('full_invalid',0)}|{c.get('clean_returned',0)}/{c.get('clean_invalid',0)}|{c.get('paired_contexts',0)}|{c.get('changed_relations',0)}/{c.get('paired_relations',0)}|")
        for k,v in c.items():totals[k]=totals.get(k,0)+v
    lines+=['',f"已采回FULL {totals.get('full_returned',0)}份；当前版本CLEAN {totals.get('clean_returned',0)}份；可评分配对{totals.get('paired_contexts',0)}条。",f"可评分部分标签变化{totals.get('changed_relations',0)}/{totals.get('paired_relations',0)}；历史已确定关系变化{totals.get('history_determined_changed',0)}/{totals.get('history_determined_relations',0)}。",'已回CLEAN中1条Nanbeige33 N8前缀输出为空白，finish_reason=length；按原2048预算保留为模型无效输出，不重跑或放宽解析。','原MiMo版本另保留218个审计通过前缀、207可评分配对；55审计失败、2格式错误、112待恢复和11历史矛盾共398。Sol169是条件补充版本，不能改称原版通过率。','每模型仅4个真实S0；前缀/随机顺序非独立大样本。当前固定前缀回答标签变化不能拼成在线多轮C/A。','', '待完成：恢复授权SSH；核对全部169续写及最终修订；核实本批GPU/锁释放；全新增证据异机同SHA备份。','最后已验证异机备份见BACKUP_LATEST.json。本轮新增证据的本地待传归档见BACKUP_PENDING.json。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(ROOT/'FINALIZATION_STATUS.json',dict(at=at,phase=res['phase'],same_assistant_self_review=True,independent_audit=False,reviewed=169,pending_review=0,cached_counts=totals,excluded_stale_clean_ids=exclusions,remote_state_unknown=True,remote_backup_of_new_evidence_verified=False,resource_release_verified=False,all_review_invariants='ALL_REVIEW_INVARIANTS.json',notified_connection_problem_once=True))
    print(json.dumps(totals))


if __name__=='__main__':main()
