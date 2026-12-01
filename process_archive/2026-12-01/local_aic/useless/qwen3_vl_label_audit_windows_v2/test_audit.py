"""离线自测，使用合成图和模拟API响应；绝不调用真实API。python -m unittest -v"""
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import audit_qwen3_vl as a


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'PNG')
    return buf.getvalue()


def good_response(ids=(1, 2)):
    return {
        'confidence': 0.91,
        'assessment_certainty': 'medium',
        'verdict': 'apparently_consistent',
        'summary': '模拟响应，仅用于测试，不是真实审查结果。',
        'class_reviews': [{'class_id': i, 'confidence': 0.90, 'status': 'consistent', 'reason': '合成测试数据。'} for i in ids],
        'issues': [],
        'limitations': ['合成数据测试。']
    }


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.requests = []
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kwargs):
        self.requests.append(kwargs)
        answer = json.dumps(self.response, ensure_ascii=False)
        if kwargs['stream']:
            # 故意加入reasoning_content、空content、空choices、最终usage测试流解析。
            return iter([
                NS(id='mock', model='mock-qwen', choices=[NS(index=0, delta=NS(content=None, reasoning_content='不保存的模拟思考'), finish_reason=None)], usage=None),
                NS(id='mock', model='mock-qwen', choices=[NS(index=0, delta=NS(content=answer), finish_reason='stop')], usage=None),
                NS(id='mock', model='mock-qwen', choices=[], usage={'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30})
            ])
        return NS(id='mock', model='mock-qwen', choices=[NS(message=NS(content=answer, refusal=None), finish_reason='stop')],
                  usage={'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30})
    def close(self):
        pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/'images').mkdir()
        (self.root/'masks').mkdir()
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:16, :, 0] = 210
        rgb[16:, :, 1] = 100
        mask = np.ones((32, 32), dtype=np.uint8)
        mask[:16] = 2
        (self.root/'images'/'0000.png').write_bytes(png_bytes(rgb))
        (self.root/'masks'/'0000.png').write_bytes(png_bytes(mask))
        (self.root/'Label.txt').write_text('LABEL_NAMES = ' + repr(a.LABELS_EXPECTED), encoding='utf-8')
        cfg = copy.deepcopy(a.DEFAULT_CONFIG)
        cfg.update(image_dir='images', mask_dir='masks', label_file='Label.txt', output_dir='out', expected_size=[32, 32], sample_size=1)
        cfg['api']['request_interval_seconds'] = 0
        cfg['api']['max_retries'] = 0
        cfg['api']['max_api_calls_per_run'] = 100
        self.cfg = cfg
        self.write_cfg()
        self.before = {p: p.read_bytes() for d in ('images', 'masks') for p in (self.root/d).iterdir()}
    def tearDown(self):
        self.temp.cleanup()
    def write_cfg(self):
        self.config_path = self.root/'config.json'
        self.config_path.write_text(json.dumps(self.cfg), encoding='utf-8')
    def assert_untouched(self):
        for p, content in self.before.items():
            self.assertEqual(p.read_bytes(), content)
    def call(self, *args):
        return a.cli(['--config', str(self.config_path), *args])
    def test_label_parse(self):
        self.assertEqual(a.load_labels(self.root/'Label.txt'), a.LABELS_EXPECTED)
    def test_palette_indices_preserved(self):
        im = Image.new('P', (32, 32), 2)
        palette = [255, 255, 255]*256
        im.putpalette(palette)
        data = io.BytesIO(); im.save(data, 'PNG')
        _, mask = a.load_pair(self.before[self.root/'images'/'0000.png'], data.getvalue(), [32,32])
        self.assertEqual(np.unique(mask).tolist(), [2])
    def test_illegal_mask_rejected(self):
        with self.assertRaises(ValueError):
            a.load_pair(self.before[self.root/'images'/'0000.png'], png_bytes(np.full((32,32),255,dtype=np.uint8)), [32,32])
    def test_rgb_mask_rejected(self):
        with self.assertRaises(ValueError):
            a.load_pair(self.before[self.root/'images'/'0000.png'], self.before[self.root/'images'/'0000.png'], [32,32])
    def test_schema_valid_and_unknown_score(self):
        self.assertEqual(a.parse_and_validate(json.dumps(good_response()), [1,2])['confidence'], 0.91)
        obj=good_response();obj['confidence']=None;obj['verdict']='not_assessable'
        self.assertIsNone(a.parse_and_validate(json.dumps(obj), [1,2])['confidence'])
    def test_schema_rejects_bad_scores(self):
        for score in (True, 92, -0.1, float('nan')):
            obj=good_response();obj['confidence']=score
            with self.assertRaises(a.InvalidAudit):
                a.parse_and_validate(json.dumps(obj), [1,2])
    def test_schema_missing_class(self):
        with self.assertRaises(a.InvalidAudit):
            a.parse_and_validate(json.dumps(good_response((1,))), [1,2])
    def test_bad_bbox_and_ignore_suggestion(self):
        obj=good_response();obj['verdict']='suspected_issue'
        issue={'issue_type':'wrong_class','severity':'high','current_class_id':2,'suggested_class_id':1,
               'bbox_1000':[900,0,100,300],'location':'左上','evidence':'测试','review_action':'测试'}
        obj['issues']=[issue]
        with self.assertRaises(a.InvalidAudit):
            a.parse_and_validate(json.dumps(obj),[1,2])
        issue['bbox_1000']=[0,0,100,300];issue['suggested_class_id']=0
        with self.assertRaises(a.InvalidAudit):
            a.parse_and_validate(json.dumps(obj),[1,2])
    def test_dry_run_has_no_api(self):
        with patch.object(a, 'APIReviewer', side_effect=AssertionError('不得创建API客户端')):
            self.assertEqual(self.call('--dry-run'),0)
        records=[json.loads(x) for x in (self.root/'out'/'results.jsonl').read_text().splitlines()]
        self.assertEqual(records[0]['status'],'prepared')
        self.assertEqual(len(records[0]['views']),4)
        self.assert_untouched()
    def test_live_requires_train_scope(self):
        with patch.object(a, 'APIReviewer', side_effect=AssertionError('不得创建API客户端')):
            self.assertEqual(self.call('--run'),2)
    def test_stream_and_nonstream(self):
        for stream in (True,False):
            api=copy.deepcopy(self.cfg['api']);api['stream']=stream
            fake=FakeClient(good_response())
            reviewer=a.APIReviewer(api,client=fake)
            response=reviewer.request([{'role':'user','content':'JSON'}],self.root/'attempts')
            self.assertEqual(a.parse_and_validate(response['answer'],[1,2])['confidence'],0.91)
            self.assertNotIn('reasoning_content',json.dumps(response))
            self.assertEqual(response['usage']['total_tokens'],30)
            self.assertEqual(fake.requests[0]['extra_body']['enable_thinking'],False)
            self.assertEqual(fake.requests[0]['response_format'],{'type':'json_object'})
    def test_thinking_disables_json_mode(self):
        api=copy.deepcopy(self.cfg['api']);api['enable_thinking']=True
        reviewer=a.APIReviewer(api,client=FakeClient(good_response()))
        kwargs=reviewer.kwargs([])
        self.assertNotIn('response_format',kwargs)
        self.assertEqual(kwargs['extra_body']['thinking_budget'],2048)
    def test_include_manifest(self):
        (self.root/'train.txt').write_text('0000\n')
        self.assertEqual(self.call('--dry-run','--include-list',str(self.root/'train.txt')),0)
    def test_manifest_reject_unknown_structure(self):
        (self.root/'split.json').write_text('{"train":["0000.png"]}')
        with self.assertRaises(a.FatalError):
            a.read_name_list(self.root/'split.json',None,'filename')
        self.assertEqual(a.read_name_list(self.root/'split.json','train','filename'),['0000.png'])
    def test_budget(self):
        api=copy.deepcopy(self.cfg['api']);api['max_api_calls_per_run']=1
        reviewer=a.APIReviewer(api,client=FakeClient(good_response()))
        reviewer.request([],self.root/'attempts')
        with self.assertRaises(a.CallLimit):
            reviewer.request([],self.root/'attempts')
    def test_full_mock_and_resume(self):
        fake=FakeClient(good_response())
        factory=lambda api: a.APIReviewer_original(api,client=fake)
        a.APIReviewer_original=a.APIReviewer
        with patch.object(a,'APIReviewer',side_effect=factory):
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
        self.assertEqual(len(fake.requests),1)
        self.assert_untouched()
        (self.root/'out'/'manual_review.csv').write_text('MY MANUAL NOTES',encoding='utf-8')
        self.assertEqual(self.call('--dry-run'),0)
        self.assertEqual((self.root/'out'/'manual_review.csv').read_text(),'MY MANUAL NOTES')
        rec=json.loads((self.root/'out'/'results.jsonl').read_text().splitlines()[0])
        self.assertEqual(rec['status'],'success')
        self.assertEqual(rec['audit']['confidence'],0.91)
        # 字符串图像内容必须为data:image/png而非本地路径。
        sent=fake.requests[0]['messages'][0]['content']
        self.assertEqual(len([x for x in sent if x['type']=='image_url']),4)
        self.assertTrue(all(x['image_url']['url'].startswith('data:image/png;base64,') for x in sent if x['type']=='image_url'))
    def test_all_ignore_no_request(self):
        (self.root/'masks'/'0000.png').write_bytes(png_bytes(np.zeros((32,32),dtype=np.uint8)))
        fake=FakeClient(good_response())
        original=a.APIReviewer
        with patch.object(a,'APIReviewer',side_effect=lambda api:original(api,client=fake)):
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
        self.assertFalse(fake.requests)
        rec=json.loads((self.root/'out'/'results.jsonl').read_text().splitlines()[0])
        self.assertEqual(rec['status'],'not_assessable')
        self.assertIsNone(rec['audit']['confidence'])
    def test_tile_views(self):
        self.cfg['tile_grid']=2;self.write_cfg()
        self.assertEqual(self.call('--dry-run'),0)
        rec=json.loads((self.root/'out'/'results.jsonl').read_text().splitlines()[0])
        self.assertEqual(len(rec['views']),12)
    def test_protect_input_dir(self):
        self.cfg['output_dir']='images/output';self.write_cfg()
        self.assertEqual(self.call('--dry-run'),2)
    def test_lock(self):
        (self.root/'out').mkdir();(self.root/'out'/'.audit.lock').write_text('test')
        self.assertEqual(self.call('--dry-run'),2)
    def test_invalid_reply_is_not_zero_score(self):
        obj=good_response();obj['confidence']=91
        fake=FakeClient(obj);original=a.APIReviewer
        with patch.object(a,'APIReviewer',side_effect=lambda api:original(api,client=fake)):
            self.assertEqual(self.call('--run','--allow-unfiltered'),2)
            self.assertEqual(self.call('--run','--allow-unfiltered'),2)
        self.assertEqual(len(fake.requests),1)
        rec=json.loads((self.root/'out'/'results.jsonl').read_text().splitlines()[0])
        self.assertEqual(rec['status'],'invalid_response')
        self.assertIsNone(rec['audit'])
        self.assertFalse((self.root/'out'/'.audit.lock').exists())

    def test_source_change_invalidates_cache(self):
        fake=FakeClient(good_response());original=a.APIReviewer
        with patch.object(a,'APIReviewer',side_effect=lambda api:original(api,client=fake)):
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
            mask=np.ones((32,32),dtype=np.uint8);mask[:16]=2;mask[0,0]=0
            (self.root/'masks'/'0000.png').write_bytes(png_bytes(mask))
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
        self.assertEqual(len(fake.requests),2)
        self.assertEqual(len(list((self.root/'out'/'items').glob('*/*/result.json'))),2)

    def test_config_change_invalidates_cache(self):
        fake=FakeClient(good_response());original=a.APIReviewer
        with patch.object(a,'APIReviewer',side_effect=lambda api:original(api,client=fake)):
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
            self.cfg['overlay_alpha']=0.45;self.write_cfg()
            self.assertEqual(self.call('--run','--allow-unfiltered'),0)
        self.assertEqual(len(fake.requests),2)

    def test_boolean_string_rejected(self):
        self.cfg['api']['enable_thinking']='false';self.write_cfg()
        self.assertEqual(self.call('--dry-run'),2)

    def test_html_and_csv_escape(self):
        self.assertIn("'=SUM",a.csv_text([{'x':'=SUM(1,2)'}],['x']))
        rec={'filename':'<script>alert(1)</script>.png','status':'error','error':'<img onerror=alert(1)>'}
        a.export_reports(self.root/'report',{rec['filename']:rec},0.8)
        text=(self.root/'report'/'html'/'0001.html').read_text()
        self.assertNotIn('<script>alert(1)</script>',text)
        self.assertIn('&lt;script&gt;',text)

    def test_missing_mask_reports_failure(self):
        (self.root/'masks'/'0000.png').unlink()
        self.assertEqual(self.call('--dry-run'),2)
        rec=json.loads((self.root/'out'/'results.jsonl').read_text().splitlines()[0])
        self.assertEqual(rec['status'],'input_error')
        self.assertIsNone(rec['audit'])

    def test_non_opaque_image_rejected(self):
        arr=np.zeros((32,32,4),dtype=np.uint8)
        with self.assertRaises(ValueError):
            a.load_pair(png_bytes(arr),self.before[self.root/'masks'/'0000.png'],[32,32])

    def test_negative_limit(self):
        self.assertEqual(self.call('--dry-run','--limit','0'),2)



    # Windows v2新增：数量、全量、目录审查、自动请求预算及续跑。
    def add_pairs(self, count):
        for i in range(1, count):
            for folder in ('images', 'masks'):
                dest = self.root / folder / f'{i:04d}.png'
                dest.write_bytes((self.root / folder / '0000.png').read_bytes())
                self.before[dest] = dest.read_bytes()

    def summary(self):
        return json.loads((self.root / 'out' / 'run_summary.latest.json').read_text(encoding='utf-8'))

    def test_local_package_paths_and_defaults(self):
        from pathlib import PureWindowsPath
        config = json.loads((Path(a.__file__).parent / 'config.json').read_text(encoding='utf-8'))
        self.assertEqual(PureWindowsPath(config['image_dir']), PureWindowsPath('D:/aic/dataset/train/train/images'))
        self.assertEqual(PureWindowsPath(config['mask_dir']), PureWindowsPath('D:/aic/dataset/train/train/masks'))
        self.assertEqual(config['sample_size'], 20)
        self.assertTrue(config['allow_directory_review'])
        self.assertFalse(config['confirm_input_is_train_only'])
        self.assertEqual(config['api']['max_api_calls_per_run'], 'auto')
        self.assertEqual(config['image_dir'], a.DEFAULT_CONFIG['image_dir'])

    def test_config_numeric_sample_size(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 3; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 0)
        self.assertEqual(self.summary()['selected_count'], 3)
        self.assertEqual(self.summary()['eligible_count'], 5)
        self.assert_untouched()

    def test_config_all_sample_size(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 'all'; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 0)
        self.assertEqual(self.summary()['selected_count'], 5)
        self.assertEqual(self.summary()['sample_size'], 'all')
        self.assert_untouched()

    def test_cli_limit_overrides_config_all(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 'all'; self.write_cfg()
        self.assertEqual(self.call('--dry-run', '--limit', '2'), 0)
        self.assertEqual(self.summary()['selected_count'], 2)

    def test_cli_all_overrides_config_numeric(self):
        self.add_pairs(5)
        self.assertEqual(self.call('--dry-run', '--all'), 0)
        self.assertEqual(self.summary()['selected_count'], 5)

    def test_sample_size_larger_than_available(self):
        self.add_pairs(3)
        self.cfg['sample_size'] = 100; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 0)
        self.assertEqual(self.summary()['selected_count'], 3)

    def test_sample_size_validation(self):
        for value in (0, -1, True, None, 2.5, '20', 'everything'):
            with self.subTest(value=value), self.assertRaises(a.FatalError):
                a.normalize_sample_size(value)
        self.assertEqual(a.normalize_sample_size(20), 20)
        self.assertEqual(a.normalize_sample_size(' ALL '), 'all')

    def test_directory_review_needs_no_manifest(self):
        self.cfg['allow_directory_review'] = True; self.write_cfg()
        fake = FakeClient(good_response()); original = a.APIReviewer
        with patch.object(a, 'APIReviewer', side_effect=lambda api: original(api, client=fake)):
            self.assertEqual(self.call('--run'), 0)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(self.summary()['selection_scope'], 'input_directory')
        self.assert_untouched()

    def test_directory_review_boolean_validation(self):
        self.cfg['allow_directory_review'] = 'true'; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 2)

    def test_auto_budget_math(self):
        self.assertEqual(a.resolve_api_call_limit('auto', 105, 2), 315)
        self.assertEqual(a.resolve_api_call_limit('auto', 6996, 2), 20988)
        self.assertEqual(a.resolve_api_call_limit(100, 6996, 2), 100)
        for value in (0, -1, True, None, 'all'):
            with self.subTest(value=value), self.assertRaises(a.FatalError):
                a.resolve_api_call_limit(value, 10, 2)

    def test_auto_budget_run(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 'all'
        self.cfg['allow_directory_review'] = True
        self.cfg['api']['max_api_calls_per_run'] = 'auto'
        self.cfg['api']['max_retries'] = 2
        self.write_cfg()
        fake = FakeClient(good_response()); original = a.APIReviewer
        with patch.object(a, 'APIReviewer', side_effect=lambda api: original(api, client=fake)):
            self.assertEqual(self.call('--run'), 0)
        self.assertEqual(len(fake.requests), 5)
        self.assertEqual(self.summary()['effective_api_call_limit'], 15)
        self.assertEqual(self.summary()['requested_api_call_limit'], 'auto')
        self.assert_untouched()

    def test_over_100_requests_not_stopped_by_old_default(self):
        api = copy.deepcopy(self.cfg['api'])
        api['max_api_calls_per_run'] = a.resolve_api_call_limit('auto', 105, 0)
        fake = FakeClient(good_response())
        reviewer = a.APIReviewer(api, client=fake)
        for _ in range(105):
            reviewer.request([], self.root / 'attempts')
        self.assertEqual(len(fake.requests), 105)
        with self.assertRaises(a.CallLimit):
            reviewer.request([], self.root / 'attempts')

    def test_manual_budget_and_three_run_resume(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 'all'; self.cfg['allow_directory_review'] = True
        self.cfg['api']['max_api_calls_per_run'] = 2; self.write_cfg()
        fake = FakeClient(good_response()); original = a.APIReviewer
        with patch.object(a, 'APIReviewer', side_effect=lambda api: original(api, client=fake)):
            self.assertEqual(self.call('--run'), 2)
            self.assertEqual(self.summary()['stop_reason'], 'api_call_limit')
            self.assertEqual(self.call('--run'), 2)
            self.assertEqual(self.call('--run'), 0)
        self.assertEqual(len(fake.requests), 5)
        self.assertEqual(self.summary()['status_counts'], {'success': 5})
        self.assert_untouched()

    def test_expanding_to_all_reuses_pilot_results(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 2; self.cfg['allow_directory_review'] = True
        self.cfg['api']['max_api_calls_per_run'] = 'auto'; self.write_cfg()
        fake = FakeClient(good_response()); original = a.APIReviewer
        with patch.object(a, 'APIReviewer', side_effect=lambda api: original(api, client=fake)):
            self.assertEqual(self.call('--run'), 0)
            self.assertEqual(len(fake.requests), 2)
            self.cfg['sample_size'] = 'all'; self.write_cfg()
            self.assertEqual(self.call('--run'), 0)
            self.assertEqual(len(fake.requests), 5)
            self.assertEqual(self.call('--run'), 0)
            self.assertEqual(len(fake.requests), 5)
        self.assert_untouched()

    def test_all_respects_exclusion_list(self):
        self.add_pairs(5)
        (self.root / 'exclude.txt').write_text('0000.png\n0001.png\n')
        self.cfg['sample_size'] = 'all'; self.cfg['exclude_list'] = 'exclude.txt'; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 0)
        self.assertEqual(self.summary()['selected_count'], 3)
        records = [json.loads(line) for line in (self.root / 'out' / 'results.jsonl').read_text().splitlines()]
        self.assertEqual({r['filename'] for r in records}, {'0002.png', '0003.png', '0004.png'})

    def test_directory_warning_mentions_fold0(self):
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            self.assertEqual(self.call('--dry-run'), 0)
        self.assertIn('不自动排除Fold0', output.getvalue())

    def test_sorted_selection_when_shuffle_disabled(self):
        self.add_pairs(5)
        self.cfg['sample_size'] = 2; self.cfg['shuffle'] = False; self.write_cfg()
        self.assertEqual(self.call('--dry-run'), 0)
        records = [json.loads(line) for line in (self.root / 'out' / 'results.jsonl').read_text().splitlines()]
        self.assertEqual({r['filename'] for r in records}, {'0000.png', '0001.png'})

    def test_cli_request_budget_override(self):
        self.cfg['api']['max_api_calls_per_run'] = 'auto'; self.write_cfg()
        self.assertEqual(self.call('--dry-run', '--max-api-calls', '17'), 0)
        self.assertEqual(self.summary()['effective_api_call_limit'], 17)

if __name__=='__main__':
    unittest.main()
