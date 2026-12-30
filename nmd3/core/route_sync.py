"""Conservative visual clock correction; only game-canvas landmarks are stored."""
from __future__ import annotations
import logging
import math
import threading
from zipfile import BadZipFile
from pathlib import Path
import cv2
import numpy as np
from nmd3.core.route_sections import SectionClock, automatic_sections, terrain_image, terrain_vector

log=logging.getLogger("nmd3.route")
SAMPLE_PERIOD=.10
BATTLE_EFFECTS=("优惠","弱火","弱雷","禁锢","混乱","死穴","幸运","弱水","弱风","绝境","独行","镜像","统一","手雷","过载","咒盾","魑魅","盾墙","饲敌")
SEASON_EFFECTS=("掣浪逐邪","墨龙缭舞","唤潮","灵愿之狩","舞霜裂冰")
def normalize_effects(text):
    return str(text or "").replace("丰浪逐邪","掣浪逐邪").replace("浪逐邪","掣浪逐邪").replace("掣掣浪逐邪","掣浪逐邪")
def effect_name(text,names):
    normalized=normalize_effects(text)
    return next((name for name in names if name in normalized),"")


def scene_signature(img):
    if img is None or img.shape[:2] != (720,1280):
        return None
    # Exclude HUD, player sprite near left, and action buttons.
    roi=img[125:565,340:1240]
    small=cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),(96,48),interpolation=cv2.INTER_AREA).astype(np.float32)
    # Contrast-normalized horizontal/vertical edges, not color/lighting.
    dx=cv2.Sobel(small,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(small,cv2.CV_32F,0,1,ksize=3)
    f=np.concatenate((dx.ravel(),dy.ravel()))
    norm=float(np.linalg.norm(f))
    if norm<300:return None
    return f/norm

def timer_signature(img):
    """White digits of the real in-battle countdown, not wall-clock OCR."""
    if img is None or img.shape[:2]!=(720,1280):return None
    roi=img[184:238,22:103]
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,2]>205)&(hsv[:,:,1]<65)).astype(np.float32)
    n=float(mask.sum())
    if not 110<n<2000:return None
    f=cv2.resize(mask,(36,24),interpolation=cv2.INTER_AREA).ravel()
    norm=float(np.linalg.norm(f))
    return f/norm if norm>.1 else None

def progress_position(img):
    """Detect the single training runner's white triangular progress marker."""
    if img is None or img.shape[:2]!=(720,1280):return None
    hsv=cv2.cvtColor(img[44:60,340:830],cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,2]>220)&(hsv[:,:,1]<55)).astype(np.uint8)*255
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    found=[]
    for x,y,w,h,area in stats[1:]:
        if 13<=w<=23 and 11<=h<=16 and 85<=area<=190:
            sub=mask[y:y+h,x:x+w];n=max(1,h//3)
            top=float((sub[:n]>0).sum());bottom=float((sub[-n:]>0).sum())
            if top>=2.5*max(1,bottom):found.append(float(340+x+w/2))
    return found[0] if len(found)==1 else None


class ProgressGuard:
    """Only stop substantial, sustained progress drift or genuine stalled progress.

    Never moves a scheduled input. Minor camera/animation differences are ignored.
    """
    def __init__(self,times,positions):
        self.times=np.asarray(times,dtype=float);self.positions=np.asarray(positions,dtype=float)
        self.bad_since=None;self.still_since=None;self.last_pos=None
    def observe(self,elapsed,img):
        if elapsed<2.5 or elapsed>self.times[-1]:return ""
        x=progress_position(img)
        if x is None:self.bad_since=None;return ""
        expected=float(np.interp(elapsed,self.times,self.positions))
        if abs(x-expected)>80:
            if self.bad_since is None:self.bad_since=elapsed
            if elapsed-self.bad_since>=1.2:return "progress_mismatch"
        else:self.bad_since=None
        if self.last_pos is None or abs(x-self.last_pos)>1:
            self.last_pos=x;self.still_since=elapsed
        elif self.still_since is not None and elapsed-self.still_since>=1.7:
            prior=float(np.interp(self.still_since,self.times,self.positions))
            if expected-prior>24:return "game_progress_stalled"
        return ""


def load_progress_guard(route,root):
    path=_trace_path(root,getattr(route,"visual_trace",""))
    if not path:return None
    try:
        with np.load(path,allow_pickle=False) as d:
            if "progress" not in d:return None
            ts=d["t"];xs=d["progress"]
            if np.shape(ts)!=np.shape(xs):return None
            good=np.isfinite(xs)&(xs>=0)
            if good.sum()<12 or good.mean()<.6:return None
            return ProgressGuard(ts[good],xs[good])
    except (OSError,KeyError,ValueError):return None


class RouteTrace:
    def __init__(self):
        self.terrain = []
        self.times=[];self.frames=[];self.timers=[];self.poses=[];self.progress=[];self._lock=threading.Lock()
    def add(self,t,img):
        if t<0 or (self.times and t-self.times[-1]<SAMPLE_PERIOD):return
        sig=scene_signature(img)
        if sig is not None:
            timer=timer_signature(img)
            with self._lock:
                self.terrain.append(terrain_image(img))
                self.times.append(float(t));self.frames.append(sig)
                self.timers.append(timer if timer is not None else np.zeros(864,dtype=np.float32));self.poses.append(pose_signature(img));pos=progress_position(img);self.progress.append(pos if pos is not None else -1.)
    def save(self,path):
        with self._lock:
            if len(self.times)<5:return False
            terrain = np.array(self.terrain, dtype=np.uint8)
            t=np.array(self.times);frames=np.array(self.frames,dtype=np.float16);timers=np.array(self.timers,dtype=np.float16);poses=np.array(self.poses,dtype=np.float16);progress=np.array(self.progress,dtype=np.float32)
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,t=t,frames=frames,timers=timers,poses=poses,progress=progress,terrain=terrain)
        return True

def _recording_path(root,value):
    if not value:return None
    folder=(Path(root)/"routes"/"recordings").resolve()
    path=(Path(root)/value).resolve()
    try:path.relative_to(folder)
    except ValueError:return None
    return path if path.is_file() else None

def _trace_path(root,value):
    p=_recording_path(root,value)
    if p:return p
    if not value:return None
    base=Path(root).resolve()
    folder=(base/"routes"/"defaults"/"assets").resolve()
    path=(base/Path(value)).resolve()
    try:path.relative_to(folder)
    except ValueError:return None
    return path if path.suffix==".npz" and path.is_file() else None


def export_default_trace(route,root,stem):
    """Copy only anonymous numeric terrain/timer/pose features; no source video."""
    if not route.visual_trace:return ""
    base=Path(root or Path(__file__).resolve().parents[2]).resolve()
    src=_trace_path(base,route.visual_trace)
    if not src:return ""
    try:
        with np.load(src,allow_pickle=False) as d:
            t=np.asarray(d["t"],dtype=float);f=np.asarray(d["frames"],dtype=np.float16)
            if t.ndim!=1 or not 5<=len(t)<=10000 or f.shape!=(len(t),9216) or not np.isfinite(t).all() or not np.isfinite(f).all() or not np.all(np.diff(t)>0):return ""
            arrays={"t":t,"frames":f}
            if "terrain" in d and d["terrain"].shape == (len(t), 28, 52):
                arrays["terrain"] = d["terrain"].astype(np.uint8)
            for key,width in (("timers",864),("poses",1344)):
                if key in d:
                    arr=np.asarray(d[key],dtype=np.float16)
                    if arr.shape==(len(t),width) and np.isfinite(arr).all():arrays[key]=arr
            if "progress" in d:
                q=np.asarray(d["progress"],dtype=np.float32)
                if q.shape==t.shape and np.isfinite(q).all():arrays["progress"]=q
        folder=base/"routes"/"defaults"/"assets"
        folder.mkdir(parents=True,exist_ok=True)
        if folder.resolve().parent.parent!= (base/"routes").resolve():return ""
        import hashlib,uuid
        digest=hashlib.sha256(t.tobytes()+f.tobytes()+
                              (arrays["terrain"].tobytes() if "terrain" in arrays else b"")).hexdigest()[:12]
        path=folder/(stem+"_"+digest+".npz")
        tmp=folder/(stem+"_"+uuid.uuid4().hex[:8]+".tmp.npz")
        if not path.is_file():np.savez_compressed(tmp,**arrays);tmp.replace(path)
        return path.relative_to(base).as_posix()
    except (OSError,ValueError,KeyError):return ""


def load_route_trace(route,root):
    sectioned = getattr(route, "clock_mode", "") == "sections"
    fresh = (getattr(route, "validation_state", "") == "draft"
             and getattr(route, "clock_mode", "") == "absolute" and route.touch_frames
             and route.segment in ("first", "second") and route.map_name != "炎之窟"
             and not getattr(route, "spatial_anchors", None))
    path=_trace_path(root,getattr(route,"visual_trace",""))
    if path:
        try:
            with np.load(path,allow_pickle=False) as data:
                t=data["t"].astype(float);frames=data["frames"].astype(np.float32);timers=data["timers"].astype(np.float32) if "timers" in data else None
                if ((sectioned or fresh) and "terrain" in data and t.ndim == 1
                        and 10 <= len(t) <= 10000 and data["terrain"].shape == (len(t), 28, 52)
                        and np.isfinite(t).all() and 0 < t[-1] < 3600):
                    terrain = [terrain_vector(img) for img in data["terrain"]]
                    return SectionClock(automatic_sections(route, t[-1]), t, terrain)
            if sectioned:
                return None
            if t.ndim==1 and frames.shape==(len(t),9216) and len(t)>=5 and np.all(np.diff(t)>0) and np.isfinite(frames).all():
                return VisualClock(t,frames,timers)
        except (OSError, ValueError, KeyError, BadZipFile, EOFError):
            log.warning("[跑法] 地标文件无法读取，跳过该文件")
    if sectioned:
        return None
    # Older user drafts already have video; decode before entering game, not after HUD.
    path=_recording_path(root,getattr(route,"recording_video",""))
    if path:
        cap=cv2.VideoCapture(str(path));trace=RouteTrace()
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps<=0:return None
            i=0;next_t=0.
            while cap.grab():
                t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not math.isfinite(t) or t<=0:t=i/fps
                i+=1
                if t<next_t:continue
                ok,img=cap.retrieve()
                if not ok:break
                if img.shape[:2]!=(720,1280):img=cv2.resize(img,(1280,720))
                trace.add(t+route.video_alignment_offset,img)
                next_t=t+SAMPLE_PERIOD
        finally:cap.release()
        if len(trace.times)>=5:return VisualClock(np.array(trace.times),np.array(trace.frames),np.array(trace.timers),legacy_video=True)
    return None

class VisualClock:
    """Match several consecutive unique visual landmarks before adjusting deadlines.

    Absolute offset is bounded; missing/ambiguous scenes never invent a correction.
    Changes are gradual and cannot replay an already-sent input.
    """
    def __init__(self,times,frames,timers=None,legacy_video=False):
        self.times=np.asarray(times,dtype=float)
        self.frames=np.ascontiguousarray(frames,dtype=np.float32)
        self.offset=0.;self._candidate=None;self._streak=0
        self.timers=np.ascontiguousarray(timers,dtype=np.float32) if timers is not None and np.shape(timers)==(len(times),864) else None
        self.legacy_video=legacy_video
        self._timer_group=None;self._timer_delta=None;self._timer_streak=0
        self._timer_baseline=None;self._timer_history=[]
        self._bad_since=None;self._ever_match=False;self._warned_drift=False
        self.last_match=None;self.max_offset=.75
        self.last_good=None;self.last_score=0.;self.last_observation=None;self.spatial_priority=False
    def observe(self,elapsed,img):
        if elapsed<.35:return None
        timer_delta=self.observe_timer(elapsed,img)
        if elapsed<.7:return None
        sig=scene_signature(img)
        if sig is None:return None
        center=elapsed+self.offset
        indices=np.where(np.abs(self.times-center)<=1.05)[0]
        if len(indices)<3:return None
        scores=np.einsum("ij,j->i",self.frames[indices],sig,optimize=False)
        pos=int(np.argmax(scores));idx=indices[pos];score=float(scores[pos])
        distinct=np.abs(self.times[indices]-self.times[idx])>=.30
        margin=score-float(np.max(scores[distinct])) if np.any(distinct) else 0.
        self.last_score=score;self.last_observation=elapsed
        threshold=.58 if self.legacy_video else .72
        if score<threshold or margin<.065:
            self._candidate=None;self._streak=0
            if self._ever_match and score<.31:
                if self._bad_since is None:self._bad_since=elapsed
                # Different animation, camera or lane is not proof of failure.
                # Freeze speculative landmark correction; the actual game endpoint
                # and relay/death guards decide success/failure.
                if elapsed-self._bad_since>2.0 and not self._warned_drift:
                    log.warning("[跑法] %.2fs画面持续不一致；保留原动作时间轴，继续核验真实终点",elapsed)
                    self._warned_drift=True
            else:self._bad_since=None
            if timer_delta is not None and not self.spatial_priority:self._adjust(timer_delta,elapsed,"game timer")
            return None
        delta=float(self.times[idx]-elapsed)
        self.last_match=(elapsed,delta,score)
        if self._candidate is not None and abs(delta-self._candidate)<=.17:
            self._streak+=1
        else:self._streak=1
        self._candidate=delta
        if self._streak<2:return None
        self.last_good=elapsed;self._ever_match=True;self._bad_since=None
        if not self.spatial_priority and timer_delta is not None and abs(delta-timer_delta)>.28:
            return None
        if abs(delta)>self.max_offset:
            if not self._warned_drift:log.warning("[跑法] 地标时间差超过可信范围，保留现有时间轴继续跑图");self._warned_drift=True
            return None
        # Once exact terrain is available, broad scene matches are for
        # identity only. Camera pans during aerial combos can resemble a
        # later wall and would shift every input leading up to it.
        if not self.spatial_priority:
            self._adjust(delta,elapsed,"landmark")
        return None
    def _adjust(self,delta,elapsed,source):
        if abs(delta)<=self.max_offset and abs(delta-self.offset)>.085:
            change=float(np.clip(delta-self.offset,-.045,.045))
            self.offset=float(np.clip(self.offset+change,-self.max_offset,self.max_offset))
            log.info("[跑法] %s %.2fs，纠偏 %+0.3fs",source,elapsed,self.offset)
    def observe_timer(self,elapsed,img):
        if self.timers is None:return None
        sig=timer_signature(img)
        if sig is None:return None
        indices=np.where(np.abs(self.times-elapsed-self.offset)<=1.7)[0]
        if len(indices)<3:return None
        scores=np.einsum("ij,j->i",self.timers[indices],sig,optimize=False)
        i=int(np.argmax(scores));best=float(scores[i])
        if best<.85:return None
        same=indices[scores>=max(.82,best-.075)]
        # A countdown digit is visible for ~1s. Multiple distant occurrences
        # are ambiguous; never treat a single OCR-looking number as a landmark.
        if not len(same) or self.times[same[-1]]-self.times[same[0]]>1.35:return None
        # Require the beginning of the run of equal digits to be visible in reference.
        first=int(same[0])
        if first==0 or first<=indices[0]:return None
        ref_start=float(self.times[first])
        if self._timer_group is None:
            self._timer_group=ref_start;return None
        if abs(ref_start-self._timer_group)<.25:return None
        self._timer_group=ref_start
        delta=ref_start-elapsed
        if self.legacy_video:
            # MP4 start PID time is approximate. Calibrate stable initial
            # difference without forcing an arbitrary shift of the original inputs.
            if self._timer_baseline is None:
                self._timer_baseline=delta;return None
            delta-=self._timer_baseline
        self._timer_history.append(delta)
        self._timer_history=self._timer_history[-3:]
        if len(self._timer_history)>=2 and max(self._timer_history)-min(self._timer_history)<=.25:
            return float(np.median(self._timer_history))
        return None

def observed_marker(frame,combat,vision,full=False):
    """A shop/Boss is a landmark, not permission to stop recording."""
    if combat.looks_like_relay_overlay(frame):return "relay"
    if combat.is_3v3_boss_battle(frame) and combat.is_3v3_boss_battle(frame,vision=vision):return "boss"
    if combat._has_bottom_run_controls(frame) or combat.is_dragon_ride(frame):return ""
    txt=vision.read_text_concat(frame,roi=(300,10,980,245))
    if "卡片商店" in txt or "抵达商店" in txt:return "shop"
    # A failed run or training-menu return is not a successful full route.
    if any(k in txt for k in ("选择忍者接力","训练失败","战斗失败")):return "relay"
    if any(k in txt for k in ("网络异常","重新连接","连接断开")):return "interrupted"
    if any(k in txt for k in ("训练胜利","战斗胜利","通关成功","训练完成","胜利")):return "complete"
    if any(k in txt for k in ("关卡选择","重新开始","训练结束","单人训练","退出训练")):return "interrupted"
    if full:
        lower=vision.read_text_concat(frame,roi=(320,245,960,718))
        if any(k in lower for k in ("勾玉","龙玉","充值","付费","购买确认")):return "unsafe"
        if any(k in lower for k in ("训练胜利","战斗胜利","通关成功","训练完成")):return "complete"
    return ""

class FullRouteGuard:
    """A full route may cross shops and bosses only at the recorded phase."""
    def __init__(self,route):
        self.phases=sorted((c.t,c.label[6:]) for c in route.checkpoints if c.label.startswith("phase:"))
        self.phase="run";self.observed_at=0.;self._lock=threading.Lock()
    def expected(self,t):
        return next((phase for when,phase in reversed(self.phases) if when<=t),"run")
    def observe(self,t,phase):
        if phase in ("run","shop","boss"):
            with self._lock:
                self.phase=phase;self.observed_at=t
    def allow(self,event_t,actual_elapsed):
        want=self.expected(event_t)
        with self._lock:
            phase=self.phase;observed_at=self.observed_at
        if want!=phase:
            # Shop clicks are never replayed on a different screen.
            if "shop" in (want,phase):return "phase_mismatch"
            if abs(actual_elapsed-event_t)<.5:return "phase_mismatch"
        if phase=="shop" and actual_elapsed-observed_at>1.0:return "phase_unverified"
        return ""


def pose_signature(img):
    # Local player + controls. This supplements terrain, not a whole-frame pixel score.
    a=img[95:560,190:435]
    a=cv2.resize(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(28,48),interpolation=cv2.INTER_AREA)
    f=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3).ravel()
    norm=np.linalg.norm(f)
    return f/max(float(norm),1e-6)

def video_samples(path,offset,period=.10):
    c=cv2.VideoCapture(str(path));out=[];next_t=0.
    try:
        fps=c.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:return []
        i=0
        while c.grab():
            t=c.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t<=0:t=i/fps
            i+=1
            if t<next_t:continue
            ok,img=c.retrieve()
            if not ok:break
            if img.shape[:2]!=(720,1280):img=cv2.resize(img,(1280,720))
            sig=scene_signature(img)
            if sig is not None:
                timer=timer_signature(img)
                out.append((t+offset,sig,pose_signature(img),timer))
            next_t=t+period
    finally:c.release()
    return out

def compare_samples(reference,replay,end_t,endpoint_ok=False,period=.5):
    """Percent of reference time windows reproduced within 250ms.

    Count missing windows as failures; a video cut short can never appear green.
    The percent is a checkpoint pass rate, NOT an invented pixel similarity.
    """
    if not reference or not replay or end_t<=0:return None
    times=np.array([x[0] for x in replay])
    ref_times=np.array([x[0] for x in reference])
    total=matched=covered=0;bad=[];errs=[]
    for t in np.arange(max(.5,reference[0][0]),end_t,period):
        ix=int(np.argmin(abs(ref_times-t)))
        if abs(ref_times[ix]-t)>.20:
            total+=1;bad.append(round(float(t),2));continue
        rt,terrain,pose,timer=reference[ix]
        candidates=np.where(abs(times-rt)<=.28)[0]
        total+=1
        if not len(candidates):bad.append(round(float(t),2));continue
        covered+=1
        scores=[]
        for idx in candidates:
            pt,ter,ps,tm=replay[idx]
            a=float(np.dot(terrain,ter));b=float(np.dot(pose,ps))
            timer_ok=timer is None or tm is None or float(np.dot(timer,tm))>=.74
            scores.append((.78*a+.22*b,a,b,timer_ok,pt))
        _,a,b,clock_ok,pt=max(scores,key=lambda x:x[0])
        if a>=.66 and b>=.32 and clock_ok:
            matched+=1;errs.append(abs(pt-rt))
        else:bad.append(round(float(t),2))
    if not total:return None
    pct=round(100*matched/total,1)
    return dict(percent=pct,matched=matched,total=total,coverage=round(100*covered/total,1),
                first_mismatch=bad[0] if bad else None,max_matched_error_ms=round(1000*max(errs),1) if errs else None,
                green=bool(endpoint_ok and matched/total>=.95 and covered/total>=.95),endpoint_ok=bool(endpoint_ok))

def trace_samples(path):
    if not path:return []
    try:
        with np.load(path,allow_pickle=False) as d:
            times=d["t"];frames=d["frames"].astype(np.float32);poses=d["poses"].astype(np.float32);timers=d["timers"].astype(np.float32)
            if frames.shape!=(len(times),9216) or poses.shape!=(len(times),1344) or timers.shape!=(len(times),864):return []
            return [(float(t),f,p,tm if np.linalg.norm(tm)>.1 else None) for t,f,p,tm in zip(times,frames,poses,timers)]
    except (ValueError,OSError,KeyError):return []

def compare_route_videos(route,replay_path,replay_offset,root,endpoint_ok=False,replay_trace=""):
    direct=trace_samples(_trace_path(root,route.visual_trace))
    direct_replay=trace_samples(_recording_path(root,replay_trace))
    if direct and direct_replay:
        result=compare_samples(direct,direct_replay,route.end_marker_t or route.duration,endpoint_ok)
        if result:result["source"]="synchronized_frames";return result

    ref=_recording_path(root,route.recording_video);play=_recording_path(root,replay_path)
    if not ref or not play:return None
    a=video_samples(ref,route.video_alignment_offset);b=video_samples(play,replay_offset)
    stop=route.end_marker_t or route.duration
    return compare_samples(a,b,stop,endpoint_ok)
