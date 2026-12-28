
import unittest,tempfile,json,struct
from pathlib import Path
from nmd3.core.background_route import compile_background_route,encode_events,encode_transport,input_event_format,load_key_curves
from nmd3.core.host_pointer import HOST_POINTER_EVENT,DOWN,MOVE,UP,pack_position
from nmd3.core.host_input import HOST_KEY_EVENT
from nmd3.core.route import Route,RouteTouchFrame

class BackgroundTests(unittest.TestCase):
    def test_abi_encoding(self):
        self.assertEqual(input_event_format(" 7f 45 4c 46 02"),"<qqHHi")
        self.assertEqual(input_event_format(" 7f 45 4c 46 01"),"<iiHHi")
        self.assertEqual(struct.unpack("<qqHHi",encode_events([(3,57,-1)],"<qqHHi")),(0,0,3,57,-1))
    def test_transport_all_bytes_avoid_ctrl_z(self):
        payload=bytes(range(256)); text=encode_transport(payload)
        self.assertNotIn(b"\x1a",text);self.assertEqual(text.count(b"\n"),1)
        octals=text.rstrip(b"\n").decode("ascii").split("\\0")[1:]
        self.assertEqual(bytes(int(o,8) for o in octals),payload)
    def test_pointer_preserves_timestamps_and_coordinates(self):
        frames=[RouteTouchFrame(t,[(HOST_POINTER_EVENT,k,pack_position(x,y))]) for t,k,x,y in [(0.2,DOWN,10,30),(.25,MOVE,20,40),(.3,UP,20,40)]]
        route=Route(name="r",touch_frames=frames)
        compiled=compile_background_route(route)
        self.assertEqual([f.t for f in compiled.touch_frames],[.2,.25,.3])
        self.assertIn((3,53,10),compiled.touch_frames[0].events)
        self.assertIn((3,54,40),compiled.touch_frames[1].events)
        self.assertIn((1,330,0),compiled.touch_frames[2].events)
        self.assertEqual(route.touch_frames,frames)
    def test_keycurve_and_pointer_multitouch(self):
        r=Route(name="r",host_key_curves={"87":[(0,1090,622),(.08,1090,622)]},
           touch_frames=[RouteTouchFrame(.1,[(HOST_POINTER_EVENT,DOWN,pack_position(190,622))]),
                RouteTouchFrame(.12,[(HOST_KEY_EVENT,87,1)]),
                RouteTouchFrame(.15,[(HOST_KEY_EVENT,87,0)]),
                RouteTouchFrame(.22,[(HOST_POINTER_EVENT,UP,pack_position(190,622))])])
        f=compile_background_route(r).touch_frames
        self.assertEqual([e.t for e in f],[.1,.12,.2,.22])
        self.assertIn((3,47,1),f[1].events)
        self.assertNotIn((1,330,0),f[2].events)
        self.assertIn((1,330,0),f[3].events)
    def test_unknown_key_rejected_without_system_input(self):
        with self.assertRaises(RuntimeError):
            compile_background_route(Route(name="r",touch_frames=[RouteTouchFrame(.1,[(HOST_KEY_EVENT,65,1)])]))
    def test_key_mapping_portable_coordinates(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/"vms"/"customizeConfigs";folder.mkdir(parents=True)
            (folder/"game_1280x720.kmp").write_text(json.dumps({"keyboardMappings":[{"class":"ClassKeyboardCurve","data":{"key":87,"secondKey":0,"curve":[{"x":10000,"y":5000,"timing":0},{"x":10000,"y":5000,"timing":80}]}}]}))
            self.assertEqual(load_key_curves(root,"game")["87"][0],(0.,1279,360))
    def test_clip_contact_at_shop(self):
        r=Route(name="r",end_marker_t=.15,touch_frames=[RouteTouchFrame(.1,[(HOST_POINTER_EVENT,DOWN,pack_position(10,10))]),RouteTouchFrame(.3,[(HOST_POINTER_EVENT,UP,pack_position(10,10))])])
        f=compile_background_route(r).touch_frames
        self.assertEqual(f[-1].t,.15);self.assertIn((1,330,0),f[-1].events)

if __name__=="__main__":unittest.main()
