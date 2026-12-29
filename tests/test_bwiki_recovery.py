"""BWIKI transport recovery is scoped to this read-only source."""
import json
import ssl
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch
from nmd3.core import gift_codes as gc
from nmd3.tasks.basic_daily import RedeemCodeTask


def ask(*codes):
    return json.dumps({'query': {'results': {c: {'printouts': {'兑换码': [c]}} for c in codes}}})


class BwikiRetryTests(unittest.TestCase):
    def fetch(self, responses):
        with patch.object(gc, '_http_get_text', side_effect=responses) as http, patch.object(gc.time, 'sleep') as sleep:
            entries, complete = gc._fetch_bwiki_with_status(timeout=12, now_ts=0)
        return [x.code for x in entries], complete, http, sleep

    def test_timeout_then_success_and_dedupe(self):
        codes, done, http, sleep = self.fetch([urllib.error.URLError('handshake timed out'), ask('abc123'), ask('abc123','def456')])
        self.assertEqual(codes,['abc123','def456']); self.assertTrue(done)
        self.assertEqual(http.call_count,3);sleep.assert_called_once_with(.8)
        self.assertEqual(http.call_args_list[0],http.call_args_list[1])
        self.assertTrue(all(c.kwargs['timeout']==6.0 for c in http.call_args_list))

    def test_persistent_failure_bounded_two_attempts(self):
        codes,done,http,sleep=self.fetch([urllib.error.URLError('EOF'), urllib.error.URLError('EOF')])
        self.assertEqual(codes,[]);self.assertFalse(done);self.assertEqual(http.call_count,2);sleep.assert_called_once()

    def test_shared_retry_budget_and_partial_codes(self):
        codes,done,http,sleep=self.fetch([TimeoutError('network timeout'),ask('abc123'),TimeoutError('second query failed')])
        self.assertEqual(codes,['abc123']);self.assertFalse(done);self.assertEqual(http.call_count,3);sleep.assert_called_once()

    def test_valid_empty_is_verified_not_offline(self):
        codes,done,http,sleep=self.fetch([ask(),ask()])
        self.assertEqual(codes,[]);self.assertTrue(done);self.assertEqual(http.call_count,2);sleep.assert_not_called()

    def test_http_403_and_certificate_fail_do_not_retry(self):
        for exc in [urllib.error.HTTPError(gc.BWIKI_API_BASE,403,'Forbidden',None,None),urllib.error.URLError(ssl.SSLCertVerificationError(1,'bad certificate'))]:
            with self.subTest(exc=exc):
                codes,done,http,sleep=self.fetch([exc]);self.assertFalse(done);self.assertEqual(http.call_count,1);sleep.assert_not_called()

    def test_healthy_other_sources_do_not_change(self):
        with patch.object(gc,'_http_get_text',side_effect=urllib.error.URLError('timeout')) as http:
            self.assertEqual(gc.fetch_custom_url_codes('https://example.com/codes'),[])
            http.assert_called_once()

    def test_collect_status_not_inferred_from_partial_nonempty(self):
        with patch.object(gc,'_fetch_bwiki_with_status',return_value=([gc.GiftCodeEntry('abc123')],False)):
            entries,stats=gc.collect_candidate_codes([],include_permanent=False)
        self.assertEqual([e.code for e in entries],['abc123']);self.assertEqual(stats['bwiki_ok'],0)

    def test_empty_offline_task_deferred_but_verified_empty_ok(self):
        nav=Mock();nav.log_dir=Path('logs');task=RedeemCodeTask(nav,{'daily':{'redeem_auto_fetch':True,'redeem_include_permanent':False}})
        for ok,wanted in [(0,'partial'),(1,'ok')]:
            with patch('nmd3.tasks.basic_daily.GiftCodeLedger'),patch('nmd3.tasks.basic_daily.collect_candidate_codes',return_value=([],{'bwiki_ok':ok})):
                self.assertEqual(task.run().status,wanted)
        nav.return_home.assert_not_called()

    def test_partial_source_with_successful_manual_code_still_deferred(self):
        nav=Mock();nav.log_dir=Path('logs');nav.return_home.return_value=True;nav.goto_home_entry.return_value=True
        task=RedeemCodeTask(nav,{'daily':{'redeem_auto_fetch':True,'redeem_auto_claim_mail':False}})
        task._ensure_redeem_modal_open=Mock(return_value=True);task._input_code_into_box=Mock(return_value=True);task._read_submit_feedback=Mock(return_value=('ok','兑换成功',False));task._is_redeem_modal_open=Mock(return_value=False)
        with patch('nmd3.tasks.basic_daily.GiftCodeLedger') as Ledger,patch('nmd3.tasks.basic_daily.collect_candidate_codes',return_value=([gc.GiftCodeEntry('abc123',source='manual')],{'bwiki':0,'manual':1,'custom_url':0,'builtin':0,'bwiki_ok':0})):
            Ledger.FINAL_STATUSES={"ok","used","expired","invalid"}
            Ledger.return_value.is_handled.return_value=False;res=task.run()
            Ledger.return_value.record.assert_called_once();self.assertEqual(res.status,'partial')


if __name__=='__main__': unittest.main()
