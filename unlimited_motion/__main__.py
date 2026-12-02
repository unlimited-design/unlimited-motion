import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree.ElementTree import ParseError

from . import backend, __version__
from . import metal


def main(argv=None):
    parser=argparse.ArgumentParser(prog="motion",description="Rig an SVG actor and render a continuous RPG take")
    parser.add_argument("--version",action="version",version=__version__)
    subs=parser.add_subparsers(dest="command",required=True)
    subs.add_parser("doctor",help="inspect local render tools and model readiness")
    setup=subs.add_parser("setup-model",help="install isolated local inference environment and pinned weights")
    setup.add_argument("--backend",choices=backend.MODELS)
    setup.add_argument("--weights-dir", type=Path, help="reuse a verified local original Baidu BF16 checkpoint")
    make=subs.add_parser("make",help="prepare actor and render its action check or its full take")
    make.add_argument("--job",type=Path,required=True)
    source=make.add_mutually_exclusive_group(required=True)
    source.add_argument("--image",type=Path,help="isolated PNG/JPEG reference; run Unlimited-SVG locally")
    source.add_argument("--svg",type=Path,help="existing self-contained SVG")
    source.add_argument("--demo",action="store_true",help="use the included authored actor")
    make.add_argument("--kind",choices=("human","animal","object"),required=True)
    make.add_argument("--take",type=Path,help="scene and choreography JSON")
    make.add_argument("--rig",type=Path,help="supplied rest-pose rig JSON")
    make.add_argument("--backend",choices=backend.MODELS)
    make.add_argument("--auto",action="store_true",help="render immediately, skipping action check")
    make.add_argument("--fresh", action="store_true", help="regenerate SVG from the image even if a trace is cached")
    review=subs.add_parser("check",help="rebuild action-check.mp4 and binding.html")
    review.add_argument("--job",type=Path,required=True)
    final=subs.add_parser("finish",help="export film.mp4 from the current job")
    final.add_argument("--job",type=Path,required=True)
    mode=final.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approve",action="store_true",help="use the inputs last previewed")
    mode.add_argument("--auto",action="store_true",help="render without preview")
    args=parser.parse_args(argv)
    try:
        if args.command=="doctor":
            print(f"unlimited-motion {__version__} | {platform.system()} {platform.machine()}")
            for name in ["rsvg-convert","ffmpeg","uv"]:
                print(f"{name}: {shutil.which(name) or 'missing'}")
            try:
                engine=backend.native()
                ready=backend.ready(backend.model_home()/engine,engine)
                if engine == "metal":
                    print(f"Metal GPU visible: {metal.gpu_available()}")
                print(f"local inference: {engine}, {'installed' if ready else 'setup required'}")
            except ValueError as exc:
                print(exc)
            return 0 if all(shutil.which(n) for n in ("ffmpeg","rsvg-convert")) else 1
        if args.command=="setup-model":
            print(backend.setup(args.backend, args.weights_dir))
            return 0
        from .workflow import prepare, check, finish
        if args.command=="make":
            if args.fresh and not args.image:
                parser.error("--fresh requires --image")
            job=prepare(args.job,args.kind,args.image,args.svg,args.take,args.rig,args.backend,args.fresh)
            print(finish(job,auto=True) if args.auto else check(job))
        elif args.command=="check":
            print(check(args.job))
        elif args.command=="finish":
            print(finish(args.job,args.approve,args.auto))
    except (OSError,ValueError,KeyError,ParseError,subprocess.SubprocessError,RuntimeError) as exc:
        print(f"motion: {exc}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    sys.exit(main())
