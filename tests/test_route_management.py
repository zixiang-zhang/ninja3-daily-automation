
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from nmd3.core.route import (Route,RouteTouchFrame,archive_route_file,list_archived_routes,
    restore_archived_route,list_routes,promote_default_route,select_match_route,route_video_path,summarize_input_timing,
    delete_route_with_media,route_artifact_paths,save_verification_and_cleanup,purge_recording_artifacts)
from nmd3.core.host_pointer import HOST_POINTER_EVENT,DOWN,UP,pack_position
from nmd3.core.route_sync import load_route_trace

class RouteManagementTests(unittest.TestCase):
    def make(self,root,name="个人路线",verified=True):
        route=Route(name=name,map_name="炎之窟",difficulty="困难",segment="first",
            end_marker="shop",end_marker_t=.5,validation_state="verified" if verified else "draft",
            comparison={"endpoint_ok":verified,"percent":29.6},
            touch_frames=[RouteTouchFrame(.1,[(HOST_POINTER_EVENT,DOWN,pack_position(30,40))]),
                          RouteTouchFrame(.2,[(HOST_POINTER_EVENT,UP,pack_position(30,40))])])
        p=root/"routes"/(name+".json");route.save(p)
        return route,p
    def test_archive_restore_no_video_removed(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);route,p=self.make(root)
            video=root/"routes"/"recordings"/"original.mp4";video.parent.mkdir();video.write_bytes(b"video")
            route.recording_video=video.relative_to(root).as_posix();route.save(p)
            before=p.read_bytes()
            dest=archive_route_file(p,root)
            self.assertFalse(p.exists());self.assertEqual(list_routes("3v3",root),[])
            self.assertEqual(dest.read_bytes(),before);self.assertTrue(video.exists())
            self.assertEqual(list_archived_routes(root),[dest])
            self.assertEqual(restore_archived_route(dest,root),p)
            self.assertEqual(p.read_bytes(),before)
    def test_delete_cleans_exclusive_media_and_keeps_shared(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r,p=self.make(root);other,q=self.make(root,"other")
            folder=root/"routes"/"recordings";folder.mkdir()
            files={n:folder/n for n in ("original.mp4","shared.mp4","old.npz","start.jpg","input.json","unrelated.mp4")}
            for f in files.values():f.write_bytes(b"video")
            r.recording_video=str(files["original.mp4"]);r.last_verification_video=str(files["shared.mp4"])
            r.start_frame=str(files["start.jpg"]);r.last_verification_input_timing=str(files["input.json"])
            r.verification_artifacts=[str(files["old.npz"])];r.save(p)
            other.recording_video=str(files["shared.mp4"]);other.save(q)
            dest,result=delete_route_with_media(p,root)
            self.assertTrue(dest.is_file());self.assertFalse(p.exists());self.assertEqual(len(result["removed"]),4)
            self.assertTrue(files["shared.mp4"].exists());self.assertTrue(files["unrelated.mp4"].exists())
            self.assertFalse(files["original.mp4"].exists());self.assertFalse(files["old.npz"].exists())
            outside=root/"outside.mp4";outside.write_bytes(b"keep")
            self.assertEqual(purge_recording_artifacts([outside],root)["removed"],[]);self.assertTrue(outside.exists())
    def test_repeat_verification_replaces_only_superseded_media(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r,p=self.make(root)
            folder=root/"routes"/"recordings";folder.mkdir()
            original=folder/"original.mp4";old=folder/"old.mp4";new=folder/"new.mp4";trace=folder/"old.npz"
            for f in (original,old,new,trace):f.write_bytes(b"video")
            r.recording_video=str(original);r.last_verification_video=str(old);r.last_verification_trace=str(trace);r.save(p)
            prev=route_artifact_paths(r,root,verification_only=True)
            r.last_verification_video=str(new);r.last_verification_trace=""
            result=save_verification_and_cleanup(r,p,prev,root)
            self.assertEqual(len(result["removed"]),2);self.assertTrue(original.exists());self.assertTrue(new.exists());self.assertFalse(old.exists());self.assertFalse(trace.exists())
            self.assertEqual(Route.load(p).last_verification_video,str(new))
    def test_archive_outside_or_template_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r,p=self.make(root);external=root/"outside.json";r.save(external)
            with self.assertRaises(ValueError):archive_route_file(external,root)
            r.is_template=True;r.save(p)
            with self.assertRaises(ValueError):archive_route_file(p,root)
    def test_default_only_and_sanitized_portable_copy(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r,p=self.make(root)
            folder=root/"routes"/"recordings";folder.mkdir()
            tr=folder/"trace.npz"
            np.savez_compressed(tr,t=np.arange(5)*.1,frames=np.ones((5,9216),dtype=np.float16),timers=np.ones((5,864),dtype=np.float16),secret=np.array(["exclude"]))
            r.visual_trace=tr.relative_to(root).as_posix()
            r.recording_video="routes/recordings/private.mp4";r.last_verification_video="routes/recordings/verify.mp4"
            r.start_frame="routes/recordings/private.jpg";r.setup_frame="routes/recordings/private_setup.jpg"
            r.battle_effect="盾墙";r.season_effect="掣浪逐邪";r.save(p)
            self.assertIsNone(select_match_route("困难","炎之窟","first",root=root))
            self.assertEqual(select_match_route("困难","炎之窟","first",r.name,root).name,r.name)
            before=p.read_bytes();dest=promote_default_route(p,root);self.assertEqual(before,p.read_bytes())
            default=Route.load(dest)
            self.assertEqual(default.owner,"default");self.assertEqual(default.recording_video,"")
            self.assertEqual(default.last_verification_video,"");self.assertEqual(default.start_frame,"");self.assertEqual(default.setup_frame,"")
            self.assertTrue(default.visual_trace.startswith("routes/defaults/assets/"))
            self.assertIsNotNone(load_route_trace(default,root))
            with np.load(root/default.visual_trace,allow_pickle=False) as d:self.assertNotIn("secret",d.files)
            self.assertTrue(all(e[0] in (0,1,3) for frame in default.touch_frames for e in frame.events))
            self.make(root,"最新个人录制")
            self.assertEqual(select_match_route("困难","炎之窟","first","作者默认跑法",root).owner,"default")
            self.assertEqual(select_match_route("困难","炎之窟","first","自动选择",root,context_text="禁锢 唤潮").owner,"default")
            with self.assertRaises(FileExistsError):promote_default_route(p,root)
            with self.assertRaises(ValueError):archive_route_file(dest,root)
    def test_input_timing_counts_missing_frames_and_hold_duration(self):
        rows=[{"expected":.1,"sent":.102,"events":[(3,47,0),(3,57,1002)]},
              {"expected":.2,"sent":.203,"events":[(3,47,0),(3,57,-1)]}]
        result=summarize_input_timing(rows,3)
        self.assertEqual(result["sent"],2);self.assertEqual(result["aligned"],2)
        self.assertEqual(result["aligned_percent"],66.7)
        self.assertEqual(result["hold_count"],1)
        self.assertAlmostEqual(result["hold_max_abs_error_ms"],1.,places=1)
    def test_draft_cannot_default_and_video_buttons(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);r,p=self.make(root,verified=False)
            with self.assertRaises(ValueError):promote_default_route(p,root)
            self.assertIsNone(route_video_path(r,root,True))
            folder=root/"routes"/"recordings";folder.mkdir()
            original=folder/"original.mp4";original.write_bytes(b"video")
            r.recording_video=original.relative_to(root).as_posix();r.last_verification_video="routes/recordings/missing.mp4"
            self.assertEqual(route_video_path(r,root),original)
            self.assertIsNone(route_video_path(r,root,True))
            r.last_verification_video=r.recording_video
            self.assertEqual(route_video_path(r,root,True),original)
            # Attempted failed verification still has a real video.
            r.last_verification_video="outside.mp4";(root/"outside.mp4").write_bytes(b"video")
            self.assertIsNone(route_video_path(r,root,True))

if __name__=="__main__":unittest.main()
