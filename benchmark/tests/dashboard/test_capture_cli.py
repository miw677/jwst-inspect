"""Agent CLI lifecycle controls without submitting compute."""
import argparse,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dashboard.capture_cli import setup,plan,read_plan,run,runtime
from dashboard.config import load_config,digest

class AgentCLI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def args(self,**kw):
        values=dict(directory=self.root/'setup',config=None,raster_python=None,reference_root=None,name='pilot',source='new_flight',renderers=['rt','pt','raster'],resolution=[1920,1080],settings=None,seeds=[50,51],wait_timeout=1)
        values.update(kw);return argparse.Namespace(**values)
    def test_setup_is_non_destructive_and_has_small_flight_defaults(self):
        args=self.args();result=setup(args);settings=json.loads(Path(result['settings']).read_text())
        self.assertEqual(settings['episode_steps'],100);self.assertIn('raster',settings['renderers'])
        before=Path(result['settings']).read_bytes()
        with self.assertRaises(ValueError):setup(args)
        self.assertEqual(Path(result['settings']).read_bytes(),before)
    def test_setup_distance_uses_metres_and_refuses_flight(self):
        result=setup(self.args(source='randomized',camera_distance=[20,45]))
        self.assertEqual(json.loads(Path(result['settings']).read_text())['camera_distance_m'],{'min':20.0,'max':45.0})
        with self.assertRaisesRegex(ValueError,'randomized'):setup(self.args(directory=self.root/'flight',camera_distance=[20,45]))
    def test_run_refuses_distance_override_instead_of_ignoring_it(self):
        import subprocess,sys
        result=subprocess.run([sys.executable,'-m','dashboard.capture_cli','run','--directory',str(self.root/'missing'),'--camera-distance','20','45'],capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('supported only by setup and plan',result.stderr)
        self.assertFalse((self.root/'missing').exists())
    def test_setup_partial_framing_is_randomized_only(self):
        result=setup(self.args(source='randomized',camera_distance=[20,45],camera_framing='partial_target'))
        self.assertEqual(json.loads(Path(result['settings']).read_text())['camera_framing'],'partial_target')
        with self.assertRaisesRegex(ValueError,'randomized'):setup(self.args(directory=self.root/'flight-framing',camera_framing='partial_target'))
    def test_setup_preserves_virtualenv_interpreter_path(self):
        venv=self.root/'env/bin';venv.mkdir(parents=True);(venv/'python').symlink_to('/usr/bin/python3')
        result=setup(self.args(raster_python=venv/'python'))
        config=json.loads(Path(result['config']).read_text())
        self.assertEqual(config['dataset_capture']['raster_python'],str(venv/'python'))
    def test_plan_never_submits_and_binds_settings(self):
        result=setup(self.args())
        args=self.args(directory=self.root/'plan',settings=Path(result['settings']),config=Path(result['config']))
        def files(settings,config):
            return {'flight.json':json.dumps({'python':'/usr/bin/python3','requested_captures':2,'experiment':'pilot','output_name':'flight_'+str(settings['seed']),'argv':['--capture'],'time_limit_minutes':5}), 'settings.json':json.dumps(settings),'submit.py':'# fixture'}
        with patch('dashboard.capture_cli.readiness'),patch('dashboard.flight_capture.files',side_effect=files),patch('dashboard.capture_cli.subprocess.run') as command:
            command.return_value.returncode=0
            result=plan(args)
            self.assertFalse(result['submitted']);self.assertEqual(command.call_count,2)
            self.assertTrue(all('--plan' in call.args[0] and '--submit' not in call.args[0] for call in command.call_args_list))
        manifest=read_plan(args.directory)
        self.assertEqual(len(manifest['entries']),2)
        (args.directory/'seed-50/settings.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):read_plan(args.directory)
    def test_runtime_exports_pinned_builder_without_installing(self):
        with patch('dashboard.capture_cli.subprocess.run') as command:
            result=runtime(self.args(directory=self.root/'runtime'));command.assert_not_called()
        self.assertFalse(result['submitted']);self.assertIn('sbatch',result['build_command'])
        self.assertTrue((self.root/'runtime/runtime-source.json').exists())
    def test_sequence_stops_and_refuses_repeated_run(self):
        root=self.root/'campaign';root.mkdir();(root/'plan.json').write_text('{}');entries=[]
        for seed in (50,51):
            folder=root/f'seed-{seed}';folder.mkdir();(folder/'flight.json').write_text('{"python":"/usr/bin/python3"}');(folder/'submit.py').write_text('')
            entries.append({'kind':'flight','seed':seed,'folder':folder.name,'output':str(root/'output')})
        manifest={'entries':entries}
        with patch('dashboard.capture_progress.subprocess.Popen') as command:
            command.return_value.pid=os.getpid();command.return_value.poll.return_value=1
            with self.assertRaisesRegex(ValueError,'No retry'):run(self.args(),root,manifest)
            self.assertEqual(command.call_count,1)
            with self.assertRaises(FileExistsError):run(self.args(),root,manifest)
            self.assertEqual(command.call_count,1)
    def test_next_seed_waits_for_verified_completion(self):
        root=self.root/'campaign';root.mkdir();(root/'plan.json').write_text('{}');entries=[]
        for seed in (50,51):
            folder=root/f'seed-{seed}';folder.mkdir();(folder/'flight.json').write_text('{"python":"/usr/bin/python3"}');(folder/'submit.py').write_text('')
            entries.append({'kind':'flight','seed':seed,'folder':folder.name,'output':str(root/'output')})
        manifest={'entries':entries}
        with patch('dashboard.capture_progress.subprocess.Popen') as command,patch('dashboard.capture_cli.inspect',return_value={'state':'incomplete'}):
            command.return_value.pid=os.getpid();command.return_value.poll.return_value=0
            with self.assertRaisesRegex(ValueError,'sequence stopped'):run(self.args(),root,manifest)
            self.assertEqual(command.call_count,1)
