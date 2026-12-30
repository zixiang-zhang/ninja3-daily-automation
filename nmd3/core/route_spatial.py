"""Conservative, position-locked jumps and route branch verification.

Use the recorded ground edge relative to the player's health bar, never
invent jumps. Unknown/hud-hidden frames cannot create a spatial correction.
The current visual calibration is measured on the Flame Cave terrain.
"""
from __future__ import annotations
import math
import threading
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

@lru_cache(maxsize=1)
def _bar_templates():
    folder=Path(__file__).resolve().parents[2]/"assets/templates"
    return tuple(t for name in ("outline","mid","partial") if (t:=cv2.imread(str(folder/f"route_healthbar_{name}.png"),cv2.IMREAD_GRAYSCALE)) is not None)

@lru_cache(maxsize=1)
def _small_bar_templates():
    return tuple(cv2.resize(t,(24,8),interpolation=cv2.INTER_AREA) for t in _bar_templates())

def _slide_icon(img):
    """The down arrow switches to a horizontal runner after the aerial drop."""
    if img is None or img.shape[:2]!=(720,1280):return None
    hsv=cv2.cvtColor(img[577:667,145:235],cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,2]>215)&(hsv[:,:,1]<45)).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if n<2:return None
    _,_,w,h,area=stats[1:][np.argmax(stats[1:,4])]
    if area < 550:
        return None
    if w >= h*1.4:
        return "slide"
    if h >= 55 and w <= 68:
        return "down"
    return None


def _ground_player(img):
    if _slide_icon(img) != "slide":
        return None
    templates=_bar_templates()
    if not templates:return None
    # The top HUD counter and the feet at the bottom are frequent false
    # positives. The calibrated grounded bar lies between these two bands.
    gray=cv2.cvtColor(img[128:470,20:720],cv2.COLOR_BGR2GRAY)
    # Coarse search at half resolution; refine just the few full-resolution
    # pixels around the unique best candidate. Same pixel-level result, far
    # less per-frame overhead near the board edge.
    small=cv2.resize(gray,(gray.shape[1]//2,gray.shape[0]//2),interpolation=cv2.INTER_AREA)
    corr = np.maximum.reduce([cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
                              for t in _small_bar_templates()])
    # The skill timer can outscore a partially filled health bar at half
    # resolution. Resolve ambiguous candidates using the full outline.
    corr[:65, :55] = -1
    candidates = []
    for _ in range(4):
        _, coarse, _, (x, y) = cv2.minMaxLoc(corr)
        if coarse < .55:
            break
        corr[max(0,y-5):y+6, max(0,x-13):x+14] = -1
        x *= 2
        y *= 2
        left, top = max(0, x-14), max(0, y-5)
        right = min(gray.shape[1], x + templates[0].shape[1] + 15)
        bottom = min(gray.shape[0], y + templates[0].shape[0] + 6)
        patch = gray[top:bottom, left:right]
        refined = np.maximum.reduce([cv2.matchTemplate(patch, t, cv2.TM_CCOEFF_NORMED)
                                     for t in templates])
        _, score, _, (xx, yy) = cv2.minMaxLoc(refined)
        candidates.append((score, left + xx, top + yy))
    if not candidates:
        return None
    score, x, y = max(candidates)
    if score < .73 or any(score - other < .06 and (abs(px-x)>16 or abs(py-y)>8)
                           for other, px, py in candidates):
        return None
    return x + 20 + templates[0].shape[1]//2, y + 128

def edge_distance(img):
    """Distance from grounded avatar to a confirmed right platform edge."""
    return _edge_from_player(img, _ground_player(img))

def _edge_from_player(img, player):
    if player is None:return None
    cx,y=player;lo=y+75;hi=min(570,y+175);left=max(0,cx-120)
    if hi-lo<20:return None
    # The body, lantern and floor sometimes merge in the upper band. Track
    # the continuous face below the feet to the first wide, bright gap.
    if 300 <= y <= 360:
        start = max(0, cx - 62)
        base = img[y+179:y+208, start:1250]
        dark = cv2.inRange(base, (0,0,0), (119,119,119)).mean(axis=0) > 175
        gaps = np.flatnonzero(np.convolve((~dark).astype(np.int32), np.ones(30, np.int32), "valid") == 30)
        if len(gaps):
            i = int(gaps[0])
            if i >= 40 and dark[:i].mean() > .93 and np.median(base[:, i:i+30].max(axis=2)) > 145:
                return start + i - cx
    mask=cv2.inRange(img[lo:hi,left:1250],(0,0,0),(124,124,124))
    _,_,st,_=cv2.connectedComponentsWithStats(mask,8)
    candidates=[]
    for xx,yy,ww,hh,area in st[1:]:
        xx+=left;yy+=lo;end=xx+ww
        if ww>60 and hh>=12 and area>=1000 and xx<=cx+35 and end>=cx-20 and end<1249 and yy>=y+85:
            # Require a visible drop below the lip. Spikes and the avatar also
            # form dark components at foot height, even in the middle of a floor.
            if end < 42 or end + 43 > 1280 or y + 209 > 720:
                continue
            base = img[y+175:y+209, end-42:end+43].max(axis=2)
            if np.median(base[:, :42]) < 105 and np.median(base[:, 45:]) > 145:
                candidates.append((int(area),int(end-cx)))
    return max(candidates)[1] if candidates else None

def wall_distance(img):
    """Distance to raised, solid terrain ahead, in the avatar body-height band."""
    player=_ground_player(img)
    if player is None:return None
    cx,y=player;lo=max(110,y+25);hi=min(565,y+90);left=min(1249,cx+20)
    if hi-lo<30:return None
    frac=cv2.inRange(img[lo:hi,left:1250],(0,0,0),(124,124,124)).mean(0)/255.
    on=None
    for i,val in enumerate(np.r_[frac>.70,False]):
        if val and on is None:on=i
        elif not val and on is not None:
            if i-on >= 80:
                # The distant mountains are dark red in the body band. A real
                # wall has a wide, much darker face continuing below the feet.
                face = img[lo:y+125, left+on:left+min(i,on+140)]
                solid = cv2.inRange(face, (0,0,0), (84,84,84))
                if np.count_nonzero(solid.mean(axis=0) > .65 * 255) >= 48:
                    return int(on+left-cx)
            on=None
    return None

def rope_line(img):
    """Thin, long dark traversable rope, not a solid platform or HUD."""
    if img is None or img.shape[:2]!=(720,1280):return False
    frac=cv2.inRange(img[120:565,150:1200],(0,0,0),(77,77,77)).mean(1)/255.
    for y in np.where(frac>.69)[0]:
        if 12<y<len(frac)-12 and np.mean(frac[y-12:y-7])<.43 and np.mean(frac[y+7:y+12])<.43:return True
    return False

def strong_rescue_flash(img):
    """Large golden/white screen-filling burst measured in the wrong-board rescue.

    Used only in a calibrated floating-platform interval where the original
    run contains no such burst; ordinary skills elsewhere are not judged.
    """
    if img is None or img.shape[:2]!=(720,1280):return False
    hsv=cv2.cvtColor(img[100:580,100:1150],cv2.COLOR_BGR2HSV)
    bright=(hsv[:,:,2]>246)&((hsv[:,:,1]<65)|((hsv[:,:,0]>=12)&(hsv[:,:,0]<=40)))
    return float(bright.mean())>.32

def _jump_times(compiled):
    times=[]
    for frame in compiled.touch_frames:
        ev=frame.events
        if any(t==3 and c==57 and v>=0 for t,c,v in ev) and any(t==3 and c==53 and 1030<=v<=1145 for t,c,v in ev) and any(t==3 and c==54 and 575<=v<=680 for t,c,v in ev):times.append(float(frame.t))
    return times

def _rapid_slides(compiled):
    downs = [f.t for f in compiled.touch_frames
             if any(t == 3 and c == 57 and v >= 0 for t,c,v in f.events)
             and any(t == 3 and c == 53 and 135 <= v <= 245 for t,c,v in f.events)
             and any(t == 3 and c == 54 and 565 <= v <= 675 for t,c,v in f.events)]
    return [(a, b) for a, b in zip(downs, downs[1:]) if .07 <= b-a <= .18]


def _aligned_video_offset(route,path,root,stop=None):
    """Screenrecord PID confirmation is not the first encoded frame time.

    Align video PTS to the synchronized original screenshot trace. Reject
    ambiguous offsets rather than extracting a jump from the wrong frame.
    """
    from nmd3.core.route_sync import _trace_path,scene_signature
    trace=_trace_path(root,getattr(route,"visual_trace",""))
    if not trace:return None
    with np.load(trace,allow_pickle=False) as data:
        ts=data['t'].astype(float);frames=data['frames'].astype(np.float32)
    offset=float(route.video_alignment_offset or 0.);cap=cv2.VideoCapture(str(path));next_t=0.;matches=[]
    try:
        while cap.grab():
            if stop is not None and stop.is_set():
                return None
            elapsed=cap.get(cv2.CAP_PROP_POS_MSEC)/1000+offset
            if elapsed<next_t:continue
            next_t=elapsed+.25
            ok,img=cap.retrieve()
            if not ok:break
            if img.shape[:2]!=(720,1280):img=cv2.resize(img,(1280,720))
            signature=scene_signature(img)
            if signature is None:continue
            ids=np.where(abs(ts-elapsed)<=1.0)[0]
            if not len(ids):continue
            scores=frames[ids]@signature;idx=ids[int(scores.argmax())]
            if float(scores.max())>=.80:matches.append(float(ts[idx]-elapsed))
    finally:cap.release()
    if len(matches)<8:return None
    low,median,high=np.percentile(matches,[10,50,90])
    if abs(median)>.65 or high-low>.22:return None
    return offset+float(median)

def _approach_speed(samples, stamp, distance):
    """Estimate the reference board speed across distinct points on approach."""
    speeds = [(d-distance)/(stamp-t) for t,d in samples
              if .06 <= stamp-t <= .27 and d-distance >= 20]
    usable = [v for v in speeds if 250 <= v <= 1800]
    if len(usable) < 2:
        return None
    low, mid, high = np.percentile(usable, [10, 50, 90])
    return round(float(mid), 1) if high-low <= .4*mid else None


def extract_spatial_record(route,compiled,root):
    """Analyze original recording once. Existing verified metadata is portable."""
    from nmd3.core.route_validation import current_passes
    terrain = route.map_name == "炎之窟"
    old=getattr(route,"spatial_anchors",None) or []
    old_rope=getattr(route,"rope_entry_t",None)
    # The second check must replay the same calibrated inputs. A changed
    # recording, map or control setting invalidates this cache.
    if current_passes(route) and getattr(route, "validation_state", "") == "draft":
        return (old, old_rope) if terrain else ([], None)
    # Re-extract draft anchors made by the older, background-sensitive detector.
    # Portable verified routes may no longer have the original video.
    if getattr(route, "validation_state", "") == "verified" and (old or old_rope is not None or getattr(route, "slide_transitions", [])):
        return (old, old_rope) if terrain else ([], None)
    # Drafts are always re-derived from their own captures. The slide control
    # belongs to the HUD and can be learned on any map using the same controls.
    route.slide_transitions = []
    pairs = _rapid_slides(compiled)
    if not terrain and not pairs:
        return [], None
    from nmd3.core.route_sync import _recording_path,_trace_path
    trace=_trace_path(root,getattr(route,"visual_trace",""));trace_times=trace_progress=None
    if trace:
        with np.load(trace,allow_pickle=False) as d:
            if "progress" in d:
                mask=np.isfinite(d["progress"])&(d["progress"]>=0)
                if mask.sum()>=5:trace_times=d["t"][mask];trace_progress=d["progress"][mask]
    path=_recording_path(root,route.recording_video)
    if not path:return [],None
    offset=_aligned_video_offset(route,path,root)
    if offset is None:return [],None
    cap=cv2.VideoCapture(str(path));anchors=[];rope=None;streak=0;first=None
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:return [],None
        times = _jump_times(compiled) if terrain else []
        j=0;frame_n=0;next_rope=0.
        icons = {pair:[] for pair in pairs}
        approach = []
        next_sample = 0.
        while cap.grab():
            elapsed=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if elapsed<=0:elapsed=frame_n/fps
            frame_n+=1;elapsed+=offset
            due=j<len(times) and elapsed>=times[j]-.02
            scan_approach = (j < len(times) and elapsed >= next_sample
                             and .06 <= times[j]-elapsed <= .27)
            scan_rope=terrain and rope is None and elapsed>=next_rope
            active_pairs = [pair for pair in pairs if pair[0]-.12 <= elapsed <= pair[1]]
            if not (due or scan_rope or active_pairs or scan_approach):continue
            ok,img=cap.retrieve()
            if not ok:break
            if img.shape[:2]!=(720,1280):img=cv2.resize(img,(1280,720))
            for pair in active_pairs:
                icons[pair].append((elapsed, _slide_icon(img)))
            if scan_approach:
                next_sample = elapsed + .033
                d = edge_distance(img)
                if d is not None and (not approach or approach[-1][1] != d):
                    approach.append((elapsed, d))
            if due:
                t=times[j];j+=1
                if abs(t-elapsed)<.08:
                    wall=wall_distance(img)
                    edge=edge_distance(img) if wall is None or wall>400 else None
                    progress_px=float(np.interp(t,trace_times,trace_progress)) if trace_times is not None else None
                    if wall is not None and 0<=wall<=400:
                        anchors.append({"t":round(t,4),"distance":int(wall),"kind":"wall","progress_px":progress_px})
                    elif edge is not None and 0<=edge<=400:
                        anchor = {"t":round(t,4),"distance":int(edge),"kind":"edge","progress_px":progress_px}
                        speed = _approach_speed(approach, elapsed, edge)
                        if speed is not None:
                            anchor["speed_px_s"] = speed
                        anchors.append(anchor)
                approach.clear()
            if scan_rope:
                next_rope=elapsed+.075
                if rope_line(img):
                    if streak==0:first=elapsed
                    streak+=1
                    if streak>=3:rope=float(first)
                else:streak=0;first=None
    finally:cap.release()
    # Only learn an air-to-slide transition when both icon states are
    # visible for multiple frames. Ground-only slide spam is left untouched.
    for (first, second), samples in icons.items():
        down = [t for t, icon in samples if icon == "down" and t <= first + .03]
        slide = [t for t, icon in samples if icon == "slide" and t >= first]
        if len(down) >= 2 and len(slide) >= 2 and 0 < slide[0]-down[-1] <= .10:
            route.slide_transitions.append({"t":round(second,4), "first":first, "transition":slide[0]})
    for anchor in anchors:
        anchor["detector"] = 3
    return anchors,rope

def review_missing_positions(route, result, root):
    """Fill gaps in live sampling using actual frames from this replay only.

    Do not overrule a measured miss, a different branch, or a rescue. A
    missing frame must have direct supporting observations at dispatch.
    """
    from dataclasses import replace
    from nmd3.core.route_sync import (_recording_path, load_route_trace,
                                      progress_position, scene_signature)
    spatial = result.get("spatial", {})
    anchors = {a["t"]:a for a in spatial.get("anchors", [])}
    applied = spatial.get("applied", [])
    if (not anchors or len(applied) != len(anchors) or not spatial.get("branch_ok")
            or spatial.get("rescue_flashes")):
        return False
    missing = [a for a in applied if not a.get("position_verified")]
    if not missing or any(a.get("observed_px") is not None for a in missing):
        return False
    path = _recording_path(root, result.get("video", ""))
    trace = result.get("trace", "")
    if (not path or path == _recording_path(root, route.recording_video)
            or not trace or trace == route.visual_trace):
        return False
    replay = replace(route, visual_trace=trace, video_alignment_offset=result.get("offset", 0.))
    offset = _aligned_video_offset(replay, path, root)
    reference = load_route_trace(route, root)
    if offset is None or reference is None:
        return False
    samples = {round(row["t"], 4):[] for row in missing}
    cap = cv2.VideoCapture(str(path))
    try:
        end = max(row["actual"] for row in missing) + .055
        while cap.grab():
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + offset
            if stamp > end:
                break
            for row in missing:
                delta = stamp - row["actual"]
                key = round(row["t"], 4)
                if abs(delta) > .055 or key not in anchors:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    continue
                if img.shape[:2] != (720, 1280):
                    img = cv2.resize(img, (1280,720))
                dist = wall_distance(img) if row["kind"] == "wall" else edge_distance(img)
                target = anchors[key]
                if dist is None or dist < 0 or abs(dist-target["distance"]) > 65:
                    continue
                x = progress_position(img)
                if x is None or target.get("progress_px") is None or abs(x-target["progress_px"]) > 3:
                    continue
                sig = getattr(reference, "signature", scene_signature)(img)
                ids = np.flatnonzero(abs(reference.times - key) <= .24)
                if sig is not None and len(ids):
                    score = float(np.einsum("ij,j->i", reference.frames[ids], sig).max())
                    samples[key].append((delta, dist, score))
    finally:
        cap.release()
    for row in missing:
        observations = samples[round(row["t"], 4)]
        if len(observations) < 2 or max(o[2] for o in observations) < .43:
            continue
        delta, dist, _ = min(observations, key=lambda o: abs(o[0]))
        if (abs(delta) <= .022 and abs(dist-row["target_px"]) <= 40
                and any(.01 <= abs(o[0]-delta) <= .045 and abs(o[1]-dist) <= 55 for o in observations)):
            row.update(observed_px=dist, position_verified=True, evidence="replay_frame",
                       frame_delta_ms=round(delta*1000, 2))
    spatial["anchors_ok"] = all(a["position_verified"] for a in applied)
    return spatial["anchors_ok"]


class SpatialJumpGate:
    """Lock key ground jumps to actual terrain and preserve the local phase.

    Earlier non-jump inputs are phase-corrected gradually in the approach;
    the jump itself may be advanced/delayed only with a confirmed landmark.
    """
    def __init__(self,anchors,rope_entry=None,scene_clock=None,slide_transitions=()):
        self.scene_clock=scene_clock
        self.slides = {s["t"]:s for s in slide_transitions}
        self._falling = set()
        self._slide_at = {}
        self._last_ground = None
        self.reference_speed = {round(a["t"], 4):a["speed_px_s"] for a in anchors
                                if a.get("kind") == "edge" and 250 <= a.get("speed_px_s", 0) <= 1800}
        self._estimated = set()
        self.landmark_progress={round(float(a["t"]),4):a.get("progress_px") for a in anchors}
        self.anchors={round(float(a["t"]),4):(str(a.get("kind","edge")),int(a["distance"])) for a in anchors if 0<=int(a["distance"])<=400}
        self.rope_entry=rope_entry;self.actual_rope=None;self._rope_first=None;self._rope_streak=0
        self._obs=[];self._lock=threading.Lock();self.applied=[];self.used=set();self.measurements=[];self._prediction={};self._phase_stamp=None;self._obs_key=None;self.rescue_flashes=[]
    def _active(self,elapsed):
        for t in sorted(self.anchors):
            if t in self.used:continue
            kind,_=self.anchors[t]
            if t-(1.2 if kind=="wall" else .9)<=elapsed<=t+.4:return t
        return None
    def _slide_window(self, elapsed):
        for key, data in self.slides.items():
            if data["first"] - .2 <= elapsed <= key + .08:
                return key
        return None

    def slide_delay(self, t, elapsed):
        key = round(t, 4)
        if key not in self._falling or not key-.15 <= elapsed <= key+.08:
            return None
        info = self.slides[key]
        # Never generate another tap. If the transition arrives late, keep the
        # recorded gap to the second press, with a bounded local wait.
        stamp = self._slide_at.get(key)
        return .075 if stamp is None else min(.075, max(0., stamp-info["transition"]))

    def near(self,elapsed):
        return self._active(elapsed) is not None or self._slide_window(elapsed) is not None

    def observe(self,elapsed,img):
        slide = self._slide_window(elapsed)
        if slide is not None:
            icon = _slide_icon(img)
            if icon == "down" and elapsed <= self.slides[slide]["first"] + .03:
                self._falling.add(slide)
            if icon == "slide" and slide in self._falling and elapsed >= self.slides[slide]["first"]:
                self._slide_at.setdefault(slide, elapsed)
        edge_keys=[t for t,(k,_) in self.anchors.items() if k=="edge"]
        if edge_keys and self.rope_entry is not None and min(edge_keys)-.1<=elapsed<=self.rope_entry+.5:
            if strong_rescue_flash(img) and (not self.rescue_flashes or elapsed-self.rescue_flashes[-1]>.5):self.rescue_flashes.append(round(elapsed,3))
        if self.rope_entry is not None and self.actual_rope is None and elapsed>=max(0,self.rope_entry-5):
            if rope_line(img):
                if self._rope_streak==0:self._rope_first=elapsed
                self._rope_streak+=1
                if self._rope_streak>=3:self.actual_rope=self._rope_first
            else:self._rope_streak=0
        key=self._active(elapsed)
        # A screenshot acquired at the press can finish processing after the
        # scheduler has committed it. It may verify a position, never re-fire it.
        if key is None:
            with self._lock:
                if self.applied and abs(elapsed - self.applied[-1]["actual"]) <= .022:
                    key = round(self.applied[-1]["t"], 4)
        if key is not None:
            kind,target=self.anchors[key]
            direct = True
            if kind == "wall":
                dist = wall_distance(img)
            else:
                # The blue board arrow can briefly hide the health bar. The
                # platform edge itself must still be visible in this frame.
                player = _ground_player(img)
                if player is not None:
                    self._last_ground = (key, elapsed, player)
                elif self._last_ground and img is not None and img.shape[:2] == (720,1280):
                    prev, stamp, pos = self._last_ground
                    if prev == key and elapsed - stamp <= .14 and 340 <= pos[1] <= 370:
                        player = (pos[0], min(pos[1], 350))
                        direct = False
                dist = _edge_from_player(img, player)
            if dist is not None and target-30<=dist<=target+400:
                # Match identity as well as distance: nearby consecutive walls
                # or floating boards can otherwise be mistaken for each other.
                from nmd3.core.route_sync import progress_position,scene_signature
                expected_progress=self.landmark_progress.get(key);actual_progress=progress_position(img)
                if expected_progress is not None and actual_progress is not None and abs(actual_progress-expected_progress)>12:return
                if self.scene_clock is not None:
                    expected_ref=key+(target-dist)/1000.
                    ids=np.where(abs(self.scene_clock.times-expected_ref)<=.32)[0]
                    sig = getattr(self.scene_clock, "signature", scene_signature)(img)
                    # A progress marker narrows the search to this platform. In
                    # its absence require a distinct scene match (multiplayer).
                    if sig is None or not len(ids):
                        return
                    score = float(np.einsum("ij,j->i", self.scene_clock.frames[ids], sig).max())
                    close = (actual_progress is not None and expected_progress is not None
                             and abs(actual_progress - expected_progress) <= 3)
                    if score < (.25 if close else .43):
                        return
                with self._lock:
                    if self._obs_key!=key:self._obs=[];self._obs_key=key
                    if self._obs and dist-self._obs[-1][1]>105:
                        # A jump to a farther boundary is a different board,
                        # not acceleration. Do not extrapolate across it.
                        self._obs=[];self._prediction.pop(key,None)
                    # A duplicate screenshot has no new motion information.
                    # Keep the first timestamp so it cannot slow the estimate.
                    repeated = (kind == "edge" and self._obs and self._obs[-1][1] == dist
                                and elapsed-self._obs[-1][0] < .15)
                    if not repeated:
                        self._obs.append((elapsed,dist))
                        self._obs = [a for a in self._obs if elapsed-a[0] <= .48][-5:]
                    self.measurements.append((round(elapsed,3),kind,int(dist)))
                    if direct:
                        self._direct = (key, elapsed, dist)
                        if key in self.used and self.applied:
                            self._check_observed(self.applied[-1])
                    if key in self.used or repeated:
                        return
                    # A runner pinned to a wall can see the same distance for
                    # half a second. This verifies position, never an early jump.
                    recent = [a for a in self._obs if elapsed - a[0] <= .19]
                    if len(recent) < 2:
                        return
                    b = recent[-1]
                    if (kind == "wall" and target <= 100
                            and all(abs(d-target) <= 42 for _, d in recent[-2:])):
                        self._prediction[key] = (key, b, 0.)
                        return
                    # Use the median pairwise velocity to tolerate repeated
                    # video frames. A lone plausible-looking strip cannot fire.
                    speeds = [(a[1]-c[1])/(c[0]-a[0])
                              for i, c in enumerate(recent) for a in recent[:i]
                              if c[0]-a[0] >= .025 and a[1]-c[1] >= 10]
                    estimated = len(speeds) < 2
                    if estimated:
                        # When the player icon is hidden near the lip, two
                        # distinct live positions can support a small advance.
                        speed = self.reference_speed.get(key)
                        if (not speed or target >= 30 or not speeds
                                or not .5*speed <= speeds[0] <= 1.6*speed):
                            return
                    else:
                        speed = float(np.median(speeds))
                    if not 250 <= speed <= 1800:
                        return
                    # Leave one display frame for the touch to reach the game
                    # on a very tight lip. The measured distance is checked at
                    # dispatch, independently of this scheduling allowance.
                    lead = .020 if kind == "edge" and target < 30 else 0.
                    crossing = elapsed + (dist-target)/speed - lead
                    current = self.scene_clock.offset if self.scene_clock is not None else 0.
                    shift = crossing + current - key
                    # A falling gap is irreversible. When still on solid
                    # ground, wait for the measured lip, not a guessed jump.
                    if estimated and not -.055 <= shift <= 0:
                        return
                    if -.14 <= shift <= (.25 if kind == "edge" else .14):
                        if estimated:
                            self._estimated.add(key)
                        else:
                            self._estimated.discard(key)
                        self._prediction[key] = (crossing, b, speed)
    def _fresh_prediction(self,key,elapsed):
        with self._lock:prediction=self._prediction.get(key)
        if prediction is None:return None
        crossing,b,speed=prediction
        if speed == 0 or elapsed-b[0] > .15 or elapsed-crossing > .045:
            return None
        return prediction
    def phase_offset(self,elapsed,current):
        key=self._active(elapsed)
        if key is None:return None
        p=self._fresh_prediction(key,elapsed)
        if p is None:return None
        crossing,b,speed=p
        stamp=(key,b[0])
        if stamp==self._phase_stamp:return None
        self._phase_stamp=stamp
        desired=key-crossing
        if (self.anchors[key][0] == "edge" and self.anchors[key][1] < 30) or abs(desired-current)<.075:return None
        # Advance the approach, not just the final jump. A single observation
        # cannot advance by more than 100ms, and held contacts never change.
        return float(np.clip(current+np.clip(desired-current,-.10,.10),-.95,.95))
    def deadline(self,t,elapsed):
        key=round(t,4)
        if key not in self.anchors or key in self.used or abs(elapsed-t)>1.15:return None
        p=self._fresh_prediction(key,elapsed)
        return max(elapsed,p[0]) if p is not None else None
    def _check_observed(self, row):
        direct = getattr(self, "_direct", None)
        if not direct:
            return
        key, stamp, distance = direct
        if key != round(row["t"], 4):
            return
        age = row["actual"] - stamp
        if abs(age) <= .022 and abs(distance - row["target_px"]) <= 40 and distance >= 0:
            row.update(observed_px=distance, position_verified=True, evidence="frame")
        elif (not row["position_verified"] and row["kind"] == "wall" and
              .022 < age <= .060 and len(self._obs) >= 2 and self._obs[-1][0] == stamp):
            # A tall wall may hide the health bar for the final frame. Two
            # consecutive direct readings can confirm, never move, that press.
            prev_t, prev_d = self._obs[-2]
            if .03 <= stamp - prev_t <= .10:
                velocity = (prev_d - distance) / (stamp - prev_t)
                projected = distance - velocity * age
                if 350 <= velocity <= 1400 and abs(projected - row["target_px"]) <= 35:
                    row.update(observed_px=round(projected, 1), position_verified=True, evidence="wall")

    def committed(self, t, elapsed, deadline):
        key = round(t, 4)
        with self._lock:
            if key not in self.anchors or key in self.used:
                return
            self.used.add(key)
            kind, target = self.anchors[key]
            prediction = self._prediction.get(key)
            predicted = None
            # A speed borrowed from the original run cannot prove that
            # this replay actually reached the takeoff point.
            if prediction is not None and key not in self._estimated:
                _, b, speed = prediction
                if 0 <= elapsed - b[0] <= .15:
                    predicted = b[1] - speed * (elapsed - b[0])
            confirmed = predicted is not None and predicted >= -5 and abs(predicted-target) <= 65
            row = {"t":t, "kind":kind, "actual":elapsed, "target_px":target,
                   "observed_px":round(predicted, 1) if predicted is not None else None,
                   "offset_ms":round((elapsed-t)*1000, 1), "position_verified":bool(confirmed),
                   "corrected":deadline is not None, "evidence":"motion" if confirmed else None}
            self._check_observed(row)
            self.applied.append(row)
    def anchors_ok(self):
        return len(self.applied)==len(self.anchors) and all(a['position_verified'] for a in self.applied)
    def branch_ok(self):
        return not self.rescue_flashes and (self.rope_entry is None or (self.actual_rope is not None and abs(self.actual_rope-self.rope_entry)<=.70))
