"""Stable launch and diagnostic commands; behavior is chosen by arguments."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from threading import Timer
import webbrowser

from .config import load_settings


def main():
    parser = argparse.ArgumentParser(prog="mygi")
    parser.add_argument("--project", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local console; no game input on startup")
    serve.add_argument("--no-browser", action="store_true")
    serve.add_argument("--reload", action="store_true", help="Reload Python source between development runs")
    commands.add_parser("scenes", help="List source identity and execution readiness")
    run = commands.add_parser('run-route', help='Teleport and execute a recorded scenario with the normal runtime')
    run.add_argument('scenario', type=Path)
    run.add_argument('--field-trial', action='store_true')
    execute=commands.add_parser('run-plan',help='Execute an existing preview without replanning')
    execute.add_argument('plan_id')
    execute.add_argument('--field-trial',action='store_true')
    route = commands.add_parser("route", help="Offline route query using registered geometry")
    route.add_argument("scene_id")
    route.add_argument("--start", nargs=3, type=float, required=True)
    route.add_argument("--goal", nargs=3, type=float, required=True)
    args = parser.parse_args()
    settings = load_settings(args.project)
    os.environ["MYGI_HOME"] = str(settings.project)
    if args.command == "serve":
        import uvicorn
        from .app import create_app
        if not args.no_browser:
            timer = Timer(1., lambda: webbrowser.open(f"http://{settings.host}:{settings.port}"))
            timer.daemon = True
            timer.start()
        if args.reload:
            uvicorn.run('mygi.app:create_app', factory=True, host=settings.host, port=settings.port,
                        reload=True, reload_dirs=[str(settings.project/'src')])
        else:
            uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
    elif args.command in ('run-route','run-plan'):
        from .runtime.route_run import run_route
        result = (run_route(settings,args.scenario,field_trial=args.field_trial) if args.command=='run-route'
                  else run_route(settings,plan_id=args.plan_id,field_trial=args.field_trial))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        from .world.scenes import SceneRepository
        scenes = SceneRepository(settings)
        if args.command == "scenes":
            result = [asdict(item) for item in scenes.list()]
        else:
            from .navigation.planner import Planner
            from mygi.perception.state import visual_capabilities
            result = Planner(settings, scenes, visual_capabilities(settings.resources)).plan(args.scene_id, args.start, args.goal).document()
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
