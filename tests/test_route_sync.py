
import unittest,tempfile
from pathlib import Path
import numpy as np,cv2
from nmd3.core.route import Route,RouteAction,RouteCheckpoint,select_match_route,segment_label,segment_from_label
from nmd3.core.route_sync import RouteTrace,VisualClock,scene_signature,FullRouteGuard,compare_samples,normalize_effects

class RouteSyncTests(unittest.TestCase):
    def test_segment_choice_exact_verified(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);folder=root/"routes"
            def put(name,segment,validation="verified",marker="shop",map_name="炎之窟",owner="default"):
                r=Route(name=name,difficulty="困难",map_name=map_name,segment=segment,owner=owner,validation_state=validation,comparison={"green":False,"endpoint_ok":True},end_marker=marker,visual_trace="routes/recordings/a.npz",checkpoints=[RouteCheckpoint(0,"phase:run")])
                r.save(folder/(name+".json"))
            put("前","first");put("后","second");put("误入首领","first",marker="boss");put("全","full",marker="complete");put("未验证","full","draft","complete");put("错误地图","full",marker="complete",map_name="鸦之巢")
            self.assertIsNone(select_match_route("困难","炎之窟","full",root=root))
            self.assertEqual(select_match_route("困难","炎之窟","first",root=root).name,"前")
            self.assertIsNone(select_match_route("困难","炎之窟","second","不使用",root))
            self.assertIsNone(select_match_route("困难","炎之窟","first","全",root))
            self.assertIsNone(select_match_route("困难","炎之窟","first","误入首领",root))
            self.assertEqual(segment_from_label(segment_label("full")),"full")
    def test_shop_cutoff_is_earliest_and_manual_stop_does_not_extend(self):
        from nmd3.core.route import RouteRecorder
        rec=RouteRecorder("dummy","dummy")
        rec.mark_end(10.0);rec.mark_end(15.0);self.assertEqual(rec._end_at,10.0)
    def test_ocr_effect_alias(self):
        self.assertEqual(normalize_effects("丰浪逐邪"),"掣浪逐邪")
        self.assertEqual(normalize_effects("浪逐邪"),"掣浪逐邪")
        self.assertEqual(normalize_effects("掣浪逐邪"),"掣浪逐邪")
    def test_actual_match_context_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            r=Route(name="r",map_name="炎之窟",difficulty="困难",validation_state="verified",comparison={"green":False,"endpoint_ok":True},end_marker="shop",battle_effect="盾墙",season_effect="掣浪逐邪")
            r.save(root/"routes"/"r.json")
            self.assertIsNone(select_match_route("困难","炎之窟","first","r",root=root,context_text="禁锢 唤潮"))
            self.assertIsNotNone(select_match_route("困难","炎之窟","first","r",root=root,context_text="盾墙 掣浪逐邪"))
    def test_full_guard_no_shop_click_on_other_page(self):
        r=Route(name="r",segment="full",checkpoints=[RouteCheckpoint(0,"phase:run"),RouteCheckpoint(4,"phase:shop"),RouteCheckpoint(8,"phase:boss")])
        g=FullRouteGuard(r)
        self.assertEqual(g.allow(4.5,4.5),"phase_mismatch")
        g.observe(4.4,"shop")
        self.assertEqual(g.allow(4.5,4.5),"")
        self.assertEqual(g.allow(5.6,5.6),"phase_unverified")
    def test_visual_clock_corrects_only_unique_repeated_landmarks(self):
        rng=np.random.default_rng(41)
        times=np.arange(0,4,.1)
        ims=[cv2.resize(rng.integers(0,256,(72,128),dtype=np.uint8),(1280,720),interpolation=cv2.INTER_NEAREST) for t in times]
        ims=[cv2.cvtColor(im,cv2.COLOR_GRAY2BGR) for im in ims]
        sigs=np.asarray([scene_signature(im) for im in ims])
        clk=VisualClock(times,sigs)
        clk.observe(1.4,ims[12]);self.assertEqual(clk.offset,0.)
        clk.observe(1.5,ims[13]);self.assertLess(clk.offset,0.)
        clk.observe(1.6,np.zeros_like(ims[0]));self.assertLessEqual(abs(clk.offset),.75)
        amb=VisualClock(times,np.repeat(sigs[:1],len(times),axis=0))
        for t in (1.,1.2,1.4):amb.observe(t,ims[0])
        self.assertEqual(amb.offset,0.)
    def test_visual_correction_never_shortens_active_touch(self):
        from nmd3.core.route import RoutePlayer,RouteTouchFrame
        from types import SimpleNamespace
        from unittest.mock import patch
        clock=[0.0];sync=SimpleNamespace(offset=0.0);sent=[]
        frames=[RouteTouchFrame(.1,[(3,47,0),(3,57,1),(1,330,1)]),RouteTouchFrame(.2,[(3,47,0),(3,57,-1),(1,330,0)]),RouteTouchFrame(.4,[(3,47,0),(3,57,2),(1,330,1)]),RouteTouchFrame(.5,[(3,47,0),(3,57,-1),(1,330,0)])]
        r=Route(name='hold-preserved',touch_frames=frames)
        def send(frame):
            sent.append((clock[0],frame.t))
            if frame.t==.1:sync.offset=.045
        def sleep(sec):clock[0]+=sec
        with patch('nmd3.core.route.time.perf_counter',side_effect=lambda:clock[0]),patch('nmd3.core.route.time.sleep',side_effect=sleep):
            outcome=RoutePlayer(r,lambda *a:None,lambda *a:None,touch_frame=send,visual_sync=sync,async_stop_watcher=False)._play(t0=0.)
        self.assertEqual(outcome,'finished')
        self.assertAlmostEqual(sent[1][0]-sent[0][0],.1,delta=.004)
        self.assertAlmostEqual(sent[2][0],.4-.045,delta=.004)
        self.assertAlmostEqual(sent[3][0]-sent[2][0],.1,delta=.004)
    def test_late_first_touch_keeps_full_duration(self):
        from nmd3.core.route import RoutePlayer,RouteTouchFrame
        from unittest.mock import patch
        clock=[.055];sent=[]
        route=Route(name='late-first',touch_frames=[RouteTouchFrame(0.,[(3,47,0),(3,57,1),(1,330,1)]),RouteTouchFrame(.079,[(3,47,0),(3,57,-1),(1,330,0)])])
        with patch('nmd3.core.route.time.perf_counter',side_effect=lambda:clock[0]),patch('nmd3.core.route.time.sleep',side_effect=lambda sec:clock.__setitem__(0,clock[0]+sec)):
            player=RoutePlayer(route,lambda *a:None,lambda *a:None,touch_frame=lambda f:sent.append(clock[0]),async_stop_watcher=False)
            self.assertEqual(player._play(t0=0.),'finished')
        self.assertAlmostEqual(sent[1]-sent[0],.079,delta=.004)
        self.assertEqual(player.input_timing['scheduled_aligned_percent'],50.)
        self.assertGreater(player.input_timing['max_correction_ms'],50.)
    def test_visual_drift_is_advisory(self):
        rng=np.random.default_rng(42)
        im=cv2.cvtColor(rng.integers(0,256,(720,1280),dtype=np.uint8),cv2.COLOR_GRAY2BGR)
        sig=scene_signature(im);clock=VisualClock(np.arange(0,10,.1),np.tile(-sig,(100,1)))
        clock._ever_match=True
        self.assertIsNone(clock.observe(1.,im));self.assertIsNone(clock.observe(4.,im))
        self.assertTrue(clock._warned_drift)
    def test_comparison_missing_or_wrong_endpoint_never_green(self):
        sig=np.ones(3,dtype=np.float32)/np.sqrt(3)
        seq=[(i*.1,sig,sig,sig) for i in range(100)]
        result=compare_samples(seq,seq,9.5,True)
        self.assertTrue(result["green"]);self.assertEqual(result["percent"],100)
        self.assertFalse(compare_samples(seq,seq[:40],9.5,True)["green"])
        self.assertFalse(compare_samples(seq,seq,9.5,False)["green"])
    def test_gui_verify_entry_gates_real_endpoint_not_visual_score(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from run_gui import Nmd3AssistantGUI
        class ImmediateThread:
            def __init__(self,target,daemon=True):self.target=target
            def start(self):self.target()
        class Button:
            def config(self,**kw):pass
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"r.json"
            for passed in (False,True):
                Route(name="r",difficulty="困难",map_name="炎之窟",validation_state="draft").save(path)
                messages=[]
                gui=SimpleNamespace(worker_thread=None,_route_recorder=None,_route_saving=False,
                    _route_busy=lambda:False,_collect_ui_into_cfg=lambda cfg,strict=True:cfg,
                    _route_verify_var=SimpleNamespace(get=lambda:"r"),_route_verify_files={"r":path},
                    _route_verify_btn=Button(),_route_verify_stop_btn=Button(),cfg={},
                    _route_log=messages.append,after=lambda delay,f:f(),_route_verify_finished=lambda:None,
                    _update_preview=lambda im:None,_route_show_comparison=lambda:None)
                def verify(*a,video_result=None,**kw):
                    self.assertIsNotNone(video_result)
                    video_result.update(video="routes/recordings/verify.mp4",offset=.1)
                    return "shop" if passed else "relay"
                result={"green":False,"percent":72. if passed else 20.,"matched":7 if passed else 2,
                        "total":10,"first_mismatch":.5,"endpoint_ok":passed}
                with patch("threading.Thread",ImmediateThread),patch("nmd3.core.route_verify.verify_route",verify),patch("nmd3.core.route_sync.compare_route_videos",return_value=result):
                    Nmd3AssistantGUI._route_verify_replay(gui)
                saved=Route.load(path)
                self.assertEqual(saved.validation_state,"verified" if passed else "draft")
                self.assertEqual(saved.comparison,result)
                self.assertEqual(saved.last_verification_video,"routes/recordings/verify.mp4")
    def test_trace_sample_gap(self):
        r=RouteTrace();rng=np.random.default_rng(2)
        im=rng.integers(0,256,(720,1280,3),dtype=np.uint8)
        for i in range(20):r.add(i*.04,im)
        self.assertTrue(5<=len(r.times)<=8)
        with tempfile.TemporaryDirectory() as d:self.assertTrue(r.save(Path(d)/"trace.npz"))

if __name__=="__main__":unittest.main()
