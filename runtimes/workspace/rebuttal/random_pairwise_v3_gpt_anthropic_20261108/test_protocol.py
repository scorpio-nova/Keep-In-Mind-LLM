import unittest,tempfile,json
from pathlib import Path
from transport import body_for,input_strings,interpret,TransportError
from common import read,HERE,digest,verify
from analyze import pair_stats,three_stats
from control import task_settlement

class ProtocolTests(unittest.TestCase):
    def test_third_inflight_request_is_not_exhausted(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);task='unit'
            for index in range(3):
                attempt=folder/'attempts'/task/str(index);attempt.mkdir(parents=True)
                (attempt/'request.json').write_text('{}')
                if index<2:(attempt/'audit.json').write_text(json.dumps({'status':'failed'}))
            self.assertEqual(task_settlement(folder,task,'gpt',{task}),'inflight')
            self.assertEqual(task_settlement(folder,task,'gpt',set()),'pending')
            (attempt/'audit.json').write_text(json.dumps({'status':'failed'}))
            self.assertEqual(task_settlement(folder,task,'gpt',{task}),'inflight')
            self.assertEqual(task_settlement(folder,task,'gpt',set()),'exhausted_unknown')
            (folder/'verdicts').mkdir();(folder/'verdicts'/(task+'.json')).write_text('{}')
            self.assertEqual(task_settlement(folder,task,'gpt',{task}),'valid')
    def test_actual_input_preserved_in_both_native_protocols(self):
        manifest=verify();job=read(next((HERE/'inputs').glob('*.json')))
        for name in ['gpt','anthropic']:
            body=body_for(manifest['judges'][name],job)
            self.assertEqual(digest(input_strings(manifest['judges'][name],body)),job['input_sha256'])
            self.assertEqual(body.get('max_output_tokens',body.get('max_tokens')),32768)
            self.assertNotIn('temperature',body)
    def test_unknowns_are_excluded(self):
        self.assertEqual(pair_stats([(True,True),(None,False),(False,False)])['both_known'],2)
        self.assertEqual(three_stats([(True,True,True),(False,None,False)])['all_known'],1)
    def test_responses_truncation_is_unknown(self):
        with self.assertRaises(TransportError):interpret({'transport':'responses'},[{'type':'response.incomplete','response':{'status':'incomplete'}}])
    def test_messages_keeps_usage_and_thinking(self):
        events=[{'type':'message_start','message':{'model':'test','usage':{'input_tokens':7}}},
            {'type':'content_block_start','index':0,'content_block':{'type':'thinking','thinking':''}},
            {'type':'content_block_delta','index':0,'delta':{'thinking':'reason'}},
            {'type':'content_block_start','index':1,'content_block':{'type':'text','text':''}},
            {'type':'content_block_delta','index':1,'delta':{'text':'{}'}},
            {'type':'message_delta','delta':{'stop_reason':'end_turn'},'usage':{'output_tokens':2}},
            {'type':'message_stop'}]
        r=interpret({'transport':'messages'},events)
        self.assertEqual(r['text'],'{}');self.assertEqual(r['usage'],{'input_tokens':7,'output_tokens':2})
        self.assertEqual(r['raw']['content'][0]['thinking'],'reason')
        with self.assertRaises(TransportError):interpret({'transport':'messages'},events[:-1])

if __name__=='__main__':unittest.main()
