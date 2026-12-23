import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree.ElementTree import ParseError

from . import backend, __version__
from . import install, metal, runtime


def main(argv=None):
    parser=argparse.ArgumentParser(prog="motion",description="Rig an SVG actor and render a continuous RPG take")
    parser.add_argument("--version",action="version",version=__version__)
    subs=parser.add_subparsers(dest="command",required=True)
    subs.add_parser("doctor",help="inspect local render tools and model readiness")
    onboarding=subs.add_parser("install",help="prepare and verify rendering and local image inference")
    onboarding.add_argument("--render-only",action="store_true",help="prepare SVG-to-MP4 rendering only")
    onboarding.add_argument("--backend",choices=backend.MODELS)
    onboarding.add_argument("--weights-dir",type=Path,help="reuse a local Metal BF16 checkpoint")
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
    final=subs.add_parser("finish",help="export film.mp4 or transparent film.webm from the current job")
    final.add_argument("--job",type=Path,required=True)
    mode=final.add_mutually_exclusive_group(required=True)
    mode.add_argument("--approve",action="store_true",help="use the inputs last previewed")
    mode.add_argument("--auto",action="store_true",help="render without preview")
    args=parser.parse_args(argv)
    try:
        if args.command=="install":
            if args.render_only and (args.backend or args.weights_dir):
                parser.error("--render-only cannot be combined with model options")
            if not args.render_only:
                engine = args.backend or backend.native()
                install.check_device(engine)
        if args.command != "setup-model":
            runtime.render_python(sys.argv[1:] if argv is None else argv, inspect_only=args.command=="doctor")
        if args.command=="install":
            install.verify_render()
            print("Render verified: SVG to H.264 MP4", flush=True)
            if not args.render_only:
                meta = install.verify_model(engine, args.weights_dir)
                print(f"Local inference verified: {engine}, fresh sample inference, SVG {meta['svg_sha256']}")
            return 0
        if args.command=="doctor":
            print(f"unlimited-motion {__version__} | {platform.system()} {platform.machine()}")
            for name in ["rsvg-convert","ffmpeg","uv"]:
                print(f"{name}: {shutil.which(name) or 'missing'}")
            try:
                engine=backend.native()
                ready=backend.ready(backend.model_home()/engine,engine)
                if engine == "metal":
                    print(f"Metal GPU visible to this process: {metal.gpu_available()}")
                print(f"local inference: {engine}, {'installed' if ready else 'setup required'}")
            except ValueError as exc:
                print(exc)
            missing = runtime.missing_render()
            print("render dependencies: " + (", ".join(missing) + " missing" if missing else "available"))
            return int(bool(missing))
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
