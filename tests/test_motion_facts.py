"""Motion geometry reuse follows source identity and swept spatial coverage."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from dataclasses import asdict
from mygi.movement.types import ActionSegment
from mygi.navigation.facts import save_facts,load_facts,source_identity


def source(key):
    return dict(geometry_sha256=key,navmesh_sha256=key,exclusions_sha256='empty',
                profile=dict(radius=.4,height=1.8))


class MotionFactsChecks(TestCase):
    def test_all_required_sources_and_versions_are_checked_without_window_shape(self):
        sources={f'{x}_0':source(f'{x}_0') for x in range(4)}
        action=ActionSegment('climb',((1.,0.,5.),(39.,10.,5.)),(),40.)
        with TemporaryDirectory() as temporary:
            directory=Path(temporary)
            save_facts(directory/'fixture-model.json','fixture','v1',
                {k:source_identity(v) for k,v in sources.items()},[asdict(action)],10.)
            maps={k:SimpleNamespace(metadata=v) for k,v in sources.items()}
            self.assertEqual(list(load_facts(directory,'fixture','v1',maps,10.)),[action])
            del maps['2_0']
            self.assertFalse(list(load_facts(directory,'fixture','v1',maps,10.)))
            maps['2_0']=SimpleNamespace(metadata=source('different geometry'))
            self.assertFalse(list(load_facts(directory,'fixture','v1',maps,10.)))
            maps['2_0']=SimpleNamespace(metadata=sources['2_0'])
            self.assertFalse(list(load_facts(directory,'fixture','v2',maps,10.)))

    def test_unchanged_positive_facts_do_not_rewrite_or_duplicate(self):
        action=asdict(ActionSegment('climb',((1.,0.,5.),(2.,2.,5.)),(),3.))
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'fixture-model.json';sources={'0_0':source('0_0')}
            save_facts(path,'fixture','v1',sources,[action,action],10.)
            before=path.stat().st_mtime_ns
            save_facts(path,'fixture','v1',sources,[action],10.)
            self.assertEqual(path.stat().st_mtime_ns,before)
            maps={'0_0':SimpleNamespace(metadata=source('0_0'))}
            self.assertEqual(len(list(load_facts(path.parent,'fixture','v1',maps,10.))),1)
