import fcntl
import hashlib
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from . import __version__,backend
from .actor import prepare_reference
from .autobind import fit
from .editor import editor
from .io import ROOT, atomic, digest, read_json, svg_tree, write_json
from .render import Stage, encode, staging_sheet
from .rig import check_rig, preset
from .score import Score, asset_path

DEMO={"human":"wayfinder","animal":"courier","object":"compass"}


@contextmanager
def locked(job):
    with (job/".motion.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another render is using this job") from exc
        yield


def prepare(job,kind,image=None,svg=None,take=None,rig=None,engine=None,fresh=False):
    job=Path(job).resolve()
    if job.exists():
        raise ValueError("Job already exists. Use check or finish on it, or choose a new directory.")
    job.parent.mkdir(parents=True,exist_ok=True)
    take=Path(take or ROOT/"examples/last-light/take.json").resolve()
    spec=read_json(take)
    if kind!="animal" and take==ROOT/"examples/last-light/take.json":
        spec["foot_anchor"]={"human":.94,"object":.90}[kind]
    Score(spec)
    rig_data=read_json(rig) if rig else preset(kind)
    check_rig(rig_data)
    if rig_data["kind"]!=kind:
        raise ValueError("Rig kind must match --kind")
    with tempfile.TemporaryDirectory(dir=job.parent) as scratch:
        tmp=Path(scratch)/"job"
        tmp.mkdir()
        for i,layer in enumerate(spec["layers"]):
            source=asset_path(layer["asset"],take.parent)
            svg_tree(source.read_bytes())
            if not layer["asset"].startswith("builtin:"):
                layer["asset"]=f"plates/{i}-{source.name}"
                atomic(tmp/layer["asset"],source.read_bytes())
        if image:
            prepare_reference(image,tmp/"reference.png",tmp/"matte.png")
            data,meta=backend.trace(tmp/"reference.png",engine,fresh=fresh)
            meta.update(source="model",input_sha256=hashlib.sha256(Path(image).read_bytes()).hexdigest())
        else:
            source=Path(svg) if svg else ROOT/"assets/cast"/(DEMO[kind]+".svg")
            data=source.read_bytes()
            meta={"source":"imported-svg" if svg else "authored-demo","name":source.name}
        svg_tree(data)
        report=fit(data,rig_data,tmp/"matte.png" if image else None,manual=bool(rig))
        check_rig(rig_data)
        if rig_data.get("hair_layers"):
            report.update(method="semantic-hair",binding="layered-hair")
        if report["method"]=="silhouette-fit" and take==ROOT/"examples/last-light/take.json":
            # The fitted drawing may be cropped much tighter than the demonstration sheets.
            feet=[v["end"][1] for k,v in rig_data["bones"].items() if k.endswith("_shin")]
            spec["foot_anchor"]=max(feet) if feet else report["visible_bounds_px"][3]/report["sample_size_px"][1]
        write_json(tmp/"binding-report.json",report)
        atomic(tmp/"actor.svg",data)
        write_json(tmp/"rig.json",rig_data)
        write_json(tmp/"take.json",spec)
        write_json(tmp/"state.json",{"version":1,"stage":"bound","actor":meta})
        editor(tmp)
        # Rename publishes a complete job; concurrent creators cannot interleave its files.
        os.rename(tmp,job)
    return job


def fingerprint(job):
    spec=read_json(job/"take.json")
    files=[job/"actor.svg",job/"rig.json",job/"take.json"]
    if (job/"matte.png").exists():
        files.append(job/"matte.png")
    files += [asset_path(l["asset"],job) for l in spec["layers"]]
    return digest(__version__.encode(),*[p.read_bytes() for p in files])


def check(job):
    with locked(job):
        snapshot=fingerprint(job)
        stage=Stage(job,(960,540),check=True)
        with tempfile.TemporaryDirectory(dir=job) as scratch:
            movie=Path(scratch)/"action-check.mp4"
            result=encode(stage,movie,12)
            sheet=Path(scratch)/"staging-review.jpg"
            ratio=min(1, 480/stage.spec["width"], 480/stage.spec["height"])
            size=tuple(max(1, round(stage.spec[k]*ratio)) for k in ("width","height"))
            staging_sheet(Stage(job,size),sheet)
            editor(job)
            if fingerprint(job)!=snapshot:
                raise ValueError("Job changed during preview. Run check again.")
            movie.replace(job/"action-check.mp4")
            sheet.replace(job/"staging-review.jpg")
        state=read_json(job/"state.json")
        state.update(stage="awaiting-review", reviewed_inputs=snapshot,preview=result)
        write_json(job/"state.json",state)
    return job/"action-check.mp4"


def finish(job,approve=False,auto=False):
    with locked(job):
        snapshot=fingerprint(job)
        state=read_json(job/"state.json")
        if not auto and (not approve or state.get("reviewed_inputs")!=snapshot or not (job/"action-check.mp4").is_file()):
            raise ValueError("Review a current action check and pass --approve, or choose --auto.")
        start=time.perf_counter()
        stage=Stage(job)
        with tempfile.TemporaryDirectory(dir=job) as scratch:
            name="film.webm" if stage.alpha else "film.mp4"
            movie=Path(scratch)/name
            result=encode(stage,movie,stage.spec["fps"],stage.spec.get("audio")=="score")
            sheet=Path(scratch)/"staging-review.jpg"
            staging_sheet(stage,sheet)
            if fingerprint(job)!=snapshot:
                raise ValueError("Job changed during export. Rerender before using the film.")
            movie.replace(job/name)
            sheet.replace(job/"staging-review.jpg")
        result["stage_and_encode_seconds"]=round(time.perf_counter()-start,3)
        state.update(stage="complete",film_inputs=snapshot,mode="auto" if auto else "approved",film=result)
        write_json(job/"state.json",state)
    return job/name
