import unittest,tempfile
from pathlib import Path
import numpy as np, cv2
from nmd3.core.host_pointer import pack_position,unpack_position,parse_ld_windows,trim_pointer_events,DOWN,MOVE,UP,HOST_POINTER_EVENT
from nmd3.core.route import Route,RouteTouchFrame,RouteAction,resolve_route
from nmd3.core.route_verify import estimate_start_landmark

class NativePointerTests(unittest.TestCase):
    def test_real_early_hud_start(self):
        from nmd3.tasks.base import CombatAdapter
        fix=Path(__file__).parent/'fixtures'
        sample=cv2.imread(str(fix/'training_early_hud.jpg'))
        self.assertFalse(CombatAdapter._has_bottom_run_controls(sample))
        self.assertTrue(CombatAdapter.is_3v3_route_start_hud(sample))
        for name in ('training_flame_setup.jpg','training_maps.jpg','training_relay.jpg'):
            self.assertFalse(CombatAdapter.is_3v3_route_start_hud(cv2.imread(str(fix/name))))
    def test_exact_instance(self):
        rows="0,a,10,11,1,0,0,1280,720,240\n1,b,20,21,1,0,0,1280,720,320"
        self.assertEqual(parse_ld_windows(rows,"127.0.0.1:5557"),(20,21))
        self.assertIsNone(parse_ld_windows(rows,"127.0.0.1:5558"))
    def test_trim_preserves_gesture(self):
        val=pack_position(180,595);move=pack_position(274,708)
        self.assertEqual(unpack_position(move),(274,708))
        events=[(1,DOWN,val),(1.1,UP,val),(10.1,DOWN,val),(10.14,MOVE,move),(10.25,UP,move),(11,DOWN,val)]
        result=trim_pointer_events(events,10,10.8)
        self.assertEqual(result,[(.1,DOWN,val),(.14,MOVE,move),(.25,UP,move)])
        r=Route(name="native",touch_frames=[RouteTouchFrame(t,[(HOST_POINTER_EVENT,k,v)]) for t,k,v in result])
        self.assertEqual(r.action_count,1)
    def test_draft_not_auto_selected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); path=root/"routes"/"r.json"
            r=Route(name="draft",map_name="鸦之巢",difficulty="危险",validation_state="draft",actions=[RouteAction(t=1,kind="tap",x=1090,y=620)])
            r.save(path);self.assertIsNone(resolve_route("3v3","鸦之巢",root=root,difficulty="危险"))
            r.validation_state="verified";r.save(path);self.assertEqual(resolve_route("3v3","鸦之巢",root=root,difficulty="危险"),path)
            other=Route(name="newer old",map_name="鸦之巢",difficulty="危险",recorded_at="2027-01-01",actions=[RouteAction(t=1,kind="tap",x=1090,y=620)])
            other.save(root/"routes"/"legacy.json")
            self.assertEqual(resolve_route("3v3","鸦之巢",root=root,difficulty="危险"),path)
    def test_landmark_shift(self):
        rng=np.random.default_rng(5);ref=np.zeros((720,1280,3),np.uint8)
        for k in range(350):
            x=int(rng.integers(400,1150));y=int(rng.integers(390,565));cv2.circle(ref,(x,y),3,(255,255,255),-1)
        moved=cv2.warpAffine(ref,np.float32([[1,0,75],[0,1,0]]),(1280,720))
        self.assertAlmostEqual(estimate_start_landmark(ref,moved),75,delta=3)
        self.assertIsNone(estimate_start_landmark(ref,np.zeros_like(ref)))
if __name__=="__main__":unittest.main()
