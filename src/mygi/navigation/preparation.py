"""Service-owned offline map jobs, independent of game sessions and input ownership."""
import json
import tomllib
from pathlib import Path
from mygi.world.provenance import source_path
from threading import Event, RLock, Thread

from mygi.records import RunRecord
from mygi.world.sector_preparation import inventory, decode_sectors, restore_sectors, build_packages
from .map_build import build_ground


class MapPreparation:
    def __init__(self, settings, planner=None, regional_router=None):
        self.settings = settings
        self.planner = planner
        self.regional_router = regional_router
        self.lock = RLock()
        self.cancelled = Event()
        self.thread = None
        self.record = None
        self.state = dict(status='idle',stage=None,run_id=None,error=None)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def start(self, operation, *, scene_id=None, seconds=60.):
        if operation not in ('inventory','decode-sectors','restore-sectors','prepare-world','build-ground','prepare-climbs','prepare-actions','index-region'):
            raise ValueError('Unknown offline map preparation operation')
        if operation in ('prepare-world','build-ground','index-region','prepare-actions') and self.regional_router is None:
            raise ValueError('Combined regional preparation needs the regional map owner')
        if operation in ('prepare-climbs','prepare-actions'):
            import math
            if operation=='prepare-climbs' and (self.planner is None or not scene_id):
                raise ValueError('Climb preparation needs a registered scene and map owner')
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError('Preparation needs a positive finite time budget')
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise ValueError('A map preparation job is already running')
            self.cancelled.clear()
            self.record = RunRecord(self.settings.runs,self.settings.project,'map-build',
                                    dict(region='mondstadt',operation=operation,sends_input=False,
                                         scene_id=scene_id,seconds=seconds))
            self.state = dict(status='running',stage=operation,run_id=self.record.id,error=None)
            self.thread = Thread(target=self._run,args=(operation,scene_id,seconds),name='map-preparation',daemon=True)
            self.thread.start()
            return dict(self.state)

    def check(self):
        if self.cancelled.is_set():
            raise InterruptedError('Map preparation cancelled')
        self.record.check()

    def progress(self, **values):
        with self.lock:
            self.state.update(values)
            self.record.output('progress',self.state)
            self.record.event('map_preparation_progress',**values)

    def _run(self, operation, scene_id=None, seconds=60.):
        status,error = 'succeeded',None
        try:
            if operation=='prepare-actions':
                report=self.regional_router.prepare_actions('mondstadt',seconds,check=self.check,progress=self.progress)
                self.record.output('traversal',report)
            elif operation=='index-region':
                report=self.regional_router.prepare_index('mondstadt',check=self.check,progress=self.progress)
                self.record.output('regional_index',report)
            elif operation == 'prepare-climbs':
                report = self.planner.prepare_climbs(scene_id,seconds,check=self.check,progress=self.progress)
                self.record.output('connections',report)
                self.progress(**report)
            elif operation == 'build-ground':
                config = tomllib.loads((self.settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
                path = self.settings.preparation_resources/config['sources']['facts']/'geometry.json'
                report = json.loads(path.read_text(encoding='utf-8'))
                if (not report.get('total') or report.get('completed') != report['total']
                        or len(report['packages']) != report['total']
                        or 'source_inventory' not in report or not report.get('water_exports')):
                    raise ValueError('Ground build requires a complete geometry manifest with water sources')
                if any(not source_path(p,self.settings).is_dir() for p in report['water_exports']):
                    raise ValueError('Prepared water source is missing')
                self.record.output('geometry',report)
            else:
                report = inventory(self.settings)
                source_inventory = report
                self.record.output('inventory',report)
                self.check()
                if operation in ('decode-sectors','restore-sectors','prepare-world'):
                    report = decode_sectors(self.settings,report,self.progress,self.check)
                    self.record.output('facts',report)
                if operation in ('restore-sectors','prepare-world'):
                    report = restore_sectors(self.settings,report,self.progress,self.check)
                    self.record.output('restoration',report)
                if operation == 'prepare-world':
                    report = build_packages(self.settings,report,source_inventory,self.progress,self.check)
                    self.record.output('geometry',report)
            if operation in ('prepare-world','build-ground'):
                self.check()
                report = build_ground(self.settings,report,self.progress,self.check)
                self.record.output('ground',report)
                if self.regional_router is not None:
                    report=self.regional_router.prepare_index('mondstadt',check=self.check,progress=self.progress)
                    self.record.output('regional_index',report)
                    report=self.regional_router.prepare_actions('mondstadt',seconds,check=self.check,progress=self.progress)
                    self.record.output('traversal',report)
        except InterruptedError as failure:
            status,error = 'cancelled',str(failure)
        except Exception as failure:
            status,error = 'failed',str(failure)
        finally:
            try:
                self.record.finish(status,error)
            except Exception as failure:
                status,error = 'failed',str(failure)
            with self.lock:
                self.state.update(status=status,error=error)

    def close(self):
        self.cancelled.set()
        if self.thread is not None:
            self.thread.join(timeout=30.)
            if self.thread.is_alive():
                raise RuntimeError('Offline map preparation did not stop')
