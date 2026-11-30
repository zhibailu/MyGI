"""External preparation must not redirect installed data or game tools."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import shutil

from mygi.config import load_settings
from mygi.world.provenance import source_path


class PreparationPathChecks(TestCase):
    def test_external_sources_keep_runtime_and_game_dependencies_local(self):
        original = replace(load_settings(), preparation=None)
        settings = replace(original, preparation=original.project.parent/'test-preparation')
        for name in ('resources', 'data', 'state', 'frontend', 'dotnet', 'client_probe', 'nav_probe'):
            self.assertEqual(getattr(settings, name), getattr(original, name))
        for directory in ('client-data', 'world-facts', 'world-heightfields', 'geometry', 'world-display'):
            recorded = settings.resources/directory/'fixture/input.json'
            self.assertEqual(source_path(str(recorded), settings),
                             settings.preparation_resources/directory/'fixture/input.json')
        # A missing external artifact must not silently read an old local copy.
        graph = settings.data/'navigation/surface-graphs/fixture/indexes/identity'
        self.assertEqual(settings.preparation_source(graph), settings.surface_graphs/'fixture/indexes/identity')
        for local in (settings.data/'runtime/current', settings.resources/'scenes/registered', settings.state/'account.json'):
            self.assertEqual(settings.preparation_source(local), local)

    def test_portable_defaults_and_explicit_local_preparation(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'config').mkdir()
            shutil.copyfile(load_settings().project/'config/defaults.toml', root/'config/defaults.toml')
            portable = load_settings(root)
            self.assertIsNone(portable.preparation)
            self.assertEqual(portable.preparation_resources, portable.resources)
            self.assertEqual(portable.preparation_state, portable.state)
            (root/'config/local.toml').write_text('[paths]\npreparation = "../separate/preparation"\n', encoding='utf-8')
            external = load_settings(root)
            self.assertEqual(external.preparation, (root/'../separate/preparation').resolve())
            self.assertEqual(external.data, portable.data)
            self.assertEqual(external.resources, portable.resources)
