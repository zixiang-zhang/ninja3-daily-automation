"""Real Flame Cave ground-edge and branch regressions."""
import unittest
from pathlib import Path
import cv2
from nmd3.core.route_spatial import edge_distance,rope_line,SpatialJumpGate,strong_rescue_flash,wall_distance
FIX=Path(__file__).parent/'fixtures'
class SpatialTests(unittest.TestCase):
    def test_real_ground_edges(self):
        self.assertGreater(edge_distance(cv2.imread(str(FIX/'route_edge_far.jpg'))),150)
        self.assertLess(edge_distance(cv2.imread(str(FIX/'route_edge_tight.jpg'))),20)
        self.assertIsNone(edge_distance(cv2.imread(str(FIX/'route_floating_board.jpg'))))
    def test_real_raised_walls_have_distinct_distance(self):
        near=wall_distance(cv2.imread(str(FIX/'route_wall_near.jpg')))
        far=wall_distance(cv2.imread(str(FIX/'route_wall_far.jpg')))
        self.assertIsNotNone(near);self.assertIsNotNone(far)
        self.assertLess(near,100);self.assertGreater(far,150)
    def test_approach_phase_changes_only_once_per_observation(self):
        gate=SpatialJumpGate([{'t':9.0,'distance':205,'kind':'wall'}])
        gate._prediction[9.0]=(8.35,(8.1,430),900.)
        self.assertAlmostEqual(gate.phase_offset(8.11,0.),.1)
        self.assertIsNone(gate.phase_offset(8.12,.1))
    def test_early_rope_is_not_correct_branch(self):
        self.assertFalse(rope_line(cv2.imread(str(FIX/'route_floating_board.jpg'))))
        rope=cv2.imread(str(FIX/'route_rope_early.jpg'));self.assertTrue(rope_line(rope))
        gate=SpatialJumpGate([],19.06)
        for t in (17.8,17.9,18.):gate.observe(t,rope)
        self.assertFalse(gate.branch_ok())
    def test_rescue_flash_not_a_pass_even_with_correct_rope_time(self):
        flash=cv2.imread(str(FIX/'route_rescue_flash.jpg'))
        self.assertTrue(strong_rescue_flash(flash))
        self.assertFalse(strong_rescue_flash(cv2.imread(str(FIX/'route_floating_board.jpg'))))
        gate=SpatialJumpGate([{'t':15.782,'distance':9}],19.06)
        gate.observe(18.,flash);gate.actual_rope=19.06
        self.assertFalse(gate.branch_ok())
    def test_ground_position_overrides_scheduled_delay(self):
        gate=SpatialJumpGate([{'t':15.782,'distance':9}])
        # Actual approach speed 800px/s. Anchor must fire before edge.
        gate._prediction[15.782]=(15.7125,(15.70,42),880.)
        dl=gate.deadline(15.782,15.71)
        self.assertIsNotNone(dl);self.assertLess(dl,15.782)
        gate.committed(15.782,dl,dl)
        self.assertTrue(gate.anchors_ok())
        self.assertLess(gate.applied[0]['offset_ms'],0)
    def test_earlier_jump_preserves_overlapping_skill_contact(self):
        from nmd3.core.route import Route,RouteTouchFrame,RoutePlayer
        from types import SimpleNamespace
        from unittest.mock import patch
        class Gate:
            def near(self,t):return False
            def phase_offset(self,elapsed,current):return None
            def deadline(self,t,elapsed):return .17 if abs(t-.20)<.0001 else None
            def committed(self,*args):pass
        def down(t,slot):return RouteTouchFrame(t,[(3,47,slot),(3,57,100+slot),(3,53,100+slot),(3,54,620),(1,330,1),(0,0,0)])
        def up(t,slot):return RouteTouchFrame(t,[(3,47,slot),(3,57,-1),(1,330,0),(0,0,0)])
        # Originally skill released before jump. With spatial advance, the jump
        # releases first; neither may shorten or stretch the other.
        route=Route(name='parallel',touch_frames=[down(.1,0),down(.2,1),up(.24,0),up(.26,1)])
        route._background_precise=True;clock=[0.];sent=[]
        with patch('nmd3.core.route.time.perf_counter',side_effect=lambda:clock[0]),patch('nmd3.core.route.time.sleep',side_effect=lambda s:clock.__setitem__(0,clock[0]+s)):
            player=RoutePlayer(route,lambda *a:None,lambda *a:None,touch_frame=lambda frame:sent.append((clock[0],frame)),visual_sync=SimpleNamespace(offset=0.),spatial_gate=Gate(),async_stop_watcher=False)
            self.assertEqual(player._play(t0=0.),'finished')
        self.assertEqual([f.t for _,f in sent],[.1,.2,.26,.24])
        self.assertAlmostEqual(sent[2][0]-sent[1][0],.06,delta=.004)
        self.assertAlmostEqual(sent[3][0]-sent[0][0],.14,delta=.004)
        self.assertNotIn((1,330,0),sent[2][1].events)
        self.assertIn((1,330,0),sent[3][1].events)
    def test_keyboard_start_keeps_complete_tap_between_capture_and_mark(self):
        from nmd3.core.host_input import HostKeyboardRecorder
        clock=[10.0];state={87:False}
        rec=HostKeyboardRecorder(key_states=lambda:dict(state),is_focused=lambda:True,clock=lambda:clock[0]);rec._last_states=dict(state);rec._was_focused=True
        clock[0]=10.02;state[87]=True;rec._poll_once()
        clock[0]=10.06;state[87]=False;rec._poll_once()
        clock[0]=10.07;rec.mark_start(10.01)
        self.assertEqual(rec.stop(),[(.01,87,1),(.05,87,0)])
    def test_adb_capture_reuses_same_serial_and_closes_surface(self):
        from unittest.mock import Mock,patch
        from threading import Lock
        from nmd3.core.adb_client import AdbClient
        client=object.__new__(AdbClient);client.serial='127.0.0.1:5557';client.adb_path='adb';client._shell_lock=Lock();client._close_shell_unlocked=Mock()
        cap=Mock();cap.serial=client.serial;cap.capture.return_value=object()
        with patch('nmd3.core.host_pointer.HostGameCapture',return_value=cap) as make:
            self.assertIs(client.screencap_route(),cap.capture.return_value)
            self.assertIs(client.screencap_route(),cap.capture.return_value)
            make.assert_called_once_with('adb',client.serial)
            self.assertEqual(cap.capture.call_count,2)
        client.close_shell();cap.close.assert_called_once();self.assertIsNone(client._route_host_capture)
    def test_ambiguous_ground_does_not_verify(self):
        gate=SpatialJumpGate([{'t':15.782,'distance':9}]);self.assertIsNone(gate.deadline(15.782,15.7));gate.committed(15.782,15.9,None);self.assertFalse(gate.anchors_ok())
    def test_match_rejects_rescued_or_unknown_landing_even_with_shop_verdict(self):
        from nmd3.core.route import Route,eligible_match_route
        route=Route(name='strict',difficulty='困难',map_name='炎之窟',segment='first',
                    validation_state='verified',end_marker='shop',spatial_anchors=[{'t':15.782,'distance':9}],
                    comparison={'endpoint_ok':True})
        def eligible():return eligible_match_route(route,route.difficulty,route.map_name,route.segment)
        self.assertFalse(eligible())
        route.comparison['spatial']={'anchors_ok':False,'branch_ok':True,'rescue_flashes':[]}
        self.assertFalse(eligible())
        route.comparison['spatial']['anchors_ok']=True
        route.comparison['spatial']['rescue_flashes']=[18.0]
        self.assertFalse(eligible())
        route.comparison['spatial']['rescue_flashes']=[]
        route.comparison['spatial']['branch_ok']=False
        self.assertFalse(eligible())
        route.comparison['spatial']['branch_ok']=True
        self.assertTrue(eligible())
        route.comparison['spatial_quality_pending']=True
        self.assertFalse(eligible())
        route.comparison['spatial_quality_pending']=False
        route.validation_state='draft'
        self.assertFalse(eligible())

if __name__=='__main__':unittest.main()
