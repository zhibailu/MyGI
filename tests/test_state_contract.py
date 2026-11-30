"""Consumer invariants and evidence independence, without game access."""
from dataclasses import replace
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import ast

from mygi.runtime.observations import ObservationStream
from mygi.movement.observability import action_perception_blockers
from mygi.state.types import StateCapabilities, Progress, Stamina
from state_fixture import state
from test_navigation_execution import segment


class StateContracts(TestCase):
    def test_common_validation_rejects_unknown_expired_nonfinite_and_non_gameplay(self):
        good=state()
        self.assertIs(good.require(10.5,1.,heading=True),good)
        for bad in (replace(good,captured=8.),replace(good,x=float('nan')),
                    replace(good,z=None),replace(good,gameplay=False),
                    replace(good,y=float('inf')),replace(good,heading=float('nan'))):
            with self.subTest(bad=bad),self.assertRaises(RuntimeError):
                bad.require(10.5,1.,heading=True)
        with self.assertRaisesRegex(RuntimeError,'stamina unavailable'):
            good.require(10.5,1.,stamina=True)
        for values in ((-1,1),(2,1),(0,0),(float('nan'),1)):
            with self.assertRaises(ValueError): Stamina(*values)

    def test_stamina_does_not_require_position_or_heading(self):
        current=state(x=None,z=None,heading=None,position_reason='occluded',
                      heading_reason='occluded',stamina=Stamina(180,240))
        self.assertIs(current.require(10.2,1.,position=False,stamina=True),current)
        with self.assertRaises(RuntimeError): current.require(10.2,1.)

    def test_numeric_source_survives_capture_failure_without_fake_frames(self):
        class Provider:
            requires_frame=False
            sequence=0
            def sample(self,frame):
                self.sequence+=1
                return state(sequence=self.sequence,frame=None,captured=perf_counter(),
                             y=7.,source='numeric-fixture',stamina=Stamina(200,240),
                             progress=Progress(True,.1,meters=.15))
            reset=Mock()
            close=Mock()
        provider=Provider();record=Mock()
        stream=ObservationStream(Mock(side_effect=OSError('capture unavailable')),provider,record)
        stream.start()
        try:
            pose=stream.wait_pose(timeout=2)
            self.assertEqual(pose.y,7.)
            self.assertIsNone(pose.frame)
            self.assertEqual(pose.progress.meters,.15)
            stream.check()
            with self.assertRaisesRegex(RuntimeError,'Capture failed'):stream.check_capture()
        finally:stream.close()
        provider.close.assert_called_once()
        observation=next(c for c in record.event.call_args_list if c.args[0]=='observation')
        self.assertIn('state_sequence',observation.kwargs)
        self.assertNotIn('sequence',observation.kwargs) # record owns its timeline identity

    def test_readonly_diagnostics_do_not_create_a_game_session(self):
        from fastapi.testclient import TestClient
        from mygi.app import create_app
        app=create_app()
        app.state.manager.session_factory=Mock(side_effect=AssertionError('Control session created'))
        with TestClient(app) as client, \
                patch('mygi.adapters.windows.memory.probe_access',return_value={'handle_opened':True}), \
                patch('mygi.adapters.windows.memory.probe_module_access',return_value={'read_winerror':5}), \
                patch('mygi.adapters.windows.native_state.probe_fields',return_value={'readable':False}):
            token=client.get('/api/session').json()['token']
            self.assertEqual(client.post('/api/state/native/access').status_code,403)
            for name in ('access','fields'):
                reply=client.post('/api/state/native/'+name,headers={'x-mygi-token':token})
                self.assertEqual(reply.status_code,200,reply.text)
            self.assertEqual(client.get('/api/status').json()['status'],'idle')
        app.state.manager.session_factory.assert_not_called()

    def test_constraints_depend_on_semantic_capability_not_template_paths(self):
        action=segment('glide',(0,5,0),(3,0,0))
        self.assertTrue(action_perception_blockers(action,StateCapabilities(gliding=False)))
        self.assertFalse(action_perception_blockers(action,StateCapabilities(gliding=True)))

    def test_state_and_execution_have_no_adapter_or_image_dependencies(self):
        from pathlib import Path
        root=Path(__file__).parents[1]/'src/mygi'
        for file in ('state/types.py','movement/traversal.py','movement/observability.py'):
            tree=ast.parse((root/file).read_text(encoding='utf-8'))
            imports=[node.module or '' for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
            self.assertFalse(any(name.startswith(('mygi.perception','mygi.adapters','mygi.runtime')) for name in imports),file)
