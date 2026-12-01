"""Worker orchestration tests use isolated fixtures; never mark production review complete."""
import tempfile,unittest,io,contextlib,sys,os,subprocess,json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import workflow,runtime,data
from console_log import Tee

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.batch=self.root/'batch';workflow.write(self.batch/'batch.json',{'fixture':True})
        self.workspace=self.root/'workspace';self.n=0
    def tearDown(self):runtime.configure();self.temp.cleanup()
    def invoke(self,stage,cancel=False,**extra):
        self.n+=1;p=self.root/f'job{self.n}'/'request.json'
        workflow.write(p,dict(workspace=str(self.workspace),batch=str(self.batch),stage=stage,**extra))
        if cancel:(p.parent/'cancel.flag').touch()
        code=workflow.run(p);return code,workflow.read(p.parent/'status.json')
    def test_preconditions_and_lock_release(self):
        code,status=self.invoke('pipeline');self.assertEqual(code,1);self.assertIn('reference',status['message'])
        with patch('archive_preview.verify_batch',return_value={'states':[1,2]}):
            code,status=self.invoke('check');self.assertEqual(code,0)
        workflow.write(self.batch/'batch.json',{'changed':True})
        code,status=self.invoke('check');self.assertEqual(code,1);self.assertIn('changed batch',status['message'])
    def test_cancel_before_mutation(self):
        with patch('archive_preview.verify_batch') as verify:
            code,status=self.invoke('check',cancel=True)
            self.assertEqual(code,1);self.assertEqual(status['status'],'cancelled');verify.assert_not_called()
    def test_pipeline_stage_order_and_failure(self):
        reference=self.root/'reference';workflow.write(reference/'playback.json',{'status':'complete'})
        workflow.write(self.workspace/'workflow.json',dict(batch=str(self.batch),batch_md5=data.md5(self.batch/'batch.json'),artifacts={'reference':str(reference)},reference_review={'playback_md5':data.md5(reference/'playback.json'),'scope':'Synthetic test fixture only'}))
        calls=[]
        def prepare(batch,out):calls.append('prepare');workflow.write(out/'prepared.json',{'fixture':True})
        def train(args):
            self.assertFalse(args.detail_optimization)
            self.assertFalse(args.progressive_supervision)
            calls.append('smoke' if args.smoke else 'full');workflow.write(Path(args.output)/'config.json',{'smoke_passed':args.smoke})
        def eval_(args):calls.append('evaluate')
        def export(args):calls.append('export')
        fake=SimpleNamespace(meta={'batch_md5':data.md5(self.batch/'batch.json')})
        with patch('data.prepare',side_effect=prepare),patch('data.Prepared',return_value=fake),patch('train.training',side_effect=train),patch('train.evaluate',side_effect=eval_),patch('train.export',side_effect=export):
            code,status=self.invoke('pipeline');self.assertEqual(code,0,status)
        self.assertEqual(calls,['prepare','smoke','evaluate','export','full','evaluate','export'])
        self.assertEqual(status['artifacts']['prediction'],status['artifacts']['full'])
        with patch('data.Prepared',return_value=fake),patch('train.training',side_effect=RuntimeError('test failure')),patch('train.evaluate') as evaluate:
            code,status=self.invoke('smoke');self.assertEqual(code,1);evaluate.assert_not_called()
            self.assertIn('test failure',status['message'])
    def test_plateau_minimum_and_accumulated_improvement(self):
        p=runtime.JointPlateau(1000,2,.01)
        self.assertFalse(p.observe(100,1));self.assertFalse(p.observe(200,1));self.assertFalse(p.observe(300,1))
        self.assertTrue(p.observe(1000,1))
        self.assertFalse(p.observe(1100,.98));self.assertEqual(p.stale,0)
        self.assertFalse(p.observe(1200,.975));self.assertFalse(p.observe(1300,.969));self.assertEqual(p.stale,0)
        p=runtime.JointPlateau(0,1,.01);p.observe(1,1);self.assertFalse(p.observe(100000,1))

    def test_shared_profile_reaches_complete_worker_pipeline(self):
        reference=self.root/'reference';workflow.write(reference/'playback.json',{'status':'complete'})
        workflow.write(self.workspace/'workflow.json',dict(batch=str(self.batch),batch_md5=data.md5(self.batch/'batch.json'),
            artifacts={'reference':str(reference)},reference_review={'playback_md5':data.md5(reference/'playback.json'),'scope':'Synthetic fixture only'}))
        fake=SimpleNamespace(meta={'batch_md5':data.md5(self.batch/'batch.json')})
        calls=[]
        def prepare(batch,out):workflow.write(out/'prepared.json',{'fixture':True})
        def shared(d,out):workflow.write(out/'shared.json',{'fixture':True})
        def training(args):
            self.assertEqual(args.architecture,'shared_light');self.assertEqual(args.protocol,'heldout')
            self.assertFalse(args.residual_base);self.assertFalse(args.progressive_supervision)
            self.assertTrue((Path(args.shared_input_dir)/'shared.json').is_file())
            calls.append('smoke' if args.smoke else 'full')
            workflow.write(Path(args.output)/'config.json',{'smoke_passed':args.smoke})
        with patch('data.prepare',side_effect=prepare),patch('data.Prepared',return_value=fake),patch('shared_inputs.prepare_shared',side_effect=shared),patch('shared_inputs.SharedInputs'),patch('shared_inputs.readiness',return_value={'status':'ready_surface'}),patch('train.training',side_effect=training),patch('train.evaluate'),patch('train.export'):
            code,status=self.invoke('pipeline',settings=dict(architecture='shared_light',protocol='heldout'))
        self.assertEqual(code,0,status);self.assertEqual(calls,['smoke','full']);self.assertIn('shared_inputs',status['artifacts'])

    def test_workbench_full_enables_acceptance_recipe(self):
        reference=self.root/'reference';workflow.write(reference/'playback.json',{'status':'complete'})
        workflow.write(self.workspace/'workflow.json',dict(batch=str(self.batch),batch_md5=data.md5(self.batch/'batch.json'),
            artifacts={'reference':str(reference)},reference_review={'playback_md5':data.md5(reference/'playback.json')}))
        plan=self.root/'quality.json';workflow.write(plan,{'views':[{'role':'train'}]})
        fake=SimpleNamespace(meta={'batch_md5':data.md5(self.batch/'batch.json')})
        seen=[]
        def prepare(batch,out):workflow.write(out/'prepared.json',{'fixture':True})
        def shared(data_,out):workflow.write(out/'shared.json',{'schema_version':2})
        def train(args):
            seen.append(args.smoke)
            for flag in ('shared_fit','shared_pair','shared_acceptance_loss'):
                self.assertEqual(getattr(args,flag),not args.smoke)
            self.assertEqual(args.steps,3000 if args.smoke else 100000)
            self.assertFalse(args.refine)
            self.assertIsNone(args.resume_run)
            workflow.write(Path(args.output)/'config.json',{'smoke_passed':args.smoke})
        with patch('data.prepare',side_effect=prepare),patch('data.Prepared',return_value=fake),patch('shared_inputs.prepare_shared',side_effect=shared),patch('shared_inputs.SharedInputs'),patch('shared_inputs.readiness',return_value={}),patch('train.training',side_effect=train),patch('train.evaluate'),patch('train.export'):
            code,status=self.invoke('pipeline',ui_profile='shared_static_v1',quality_plan=str(plan),settings=dict(architecture='shared_light',protocol='heldout',quality_driven=True))
        self.assertEqual(code,0,status);self.assertEqual(seen,[True,False])

    def test_shared_profile_rejects_all_state_reconstruction(self):
        code,status=self.invoke('shared_check',settings=dict(architecture='shared_light',protocol='reconstruction'))
        self.assertEqual(code,1);self.assertIn('held-out',status['message'])

    def test_shared_ui_rejects_legacy_settings_and_workspace(self):
        code,status=self.invoke('check',ui_profile='shared_static_v1',settings=dict(architecture='ndgi',protocol='reconstruction'))
        self.assertEqual(code,1);self.assertIn('shared_light / heldout',status['message'])
        settings=dict(architecture='shared_light',protocol='heldout',quality_driven=True,independent_state_slices=True)
        code,status=self.invoke('check',ui_profile='shared_static_v1',settings=settings)
        self.assertEqual(code,1);self.assertIn('Legacy experiment',status['message'])
        old=self.root/'old';workflow.write(old/'config.json',dict(architecture='ndgi'))
        workflow.write(self.workspace/'workflow.json',dict(batch=str(self.batch),batch_md5=data.md5(self.batch/'batch.json'),artifacts={'full':str(old)}))
        settings['independent_state_slices']=False
        code,status=self.invoke('check',ui_profile='shared_static_v1',settings=settings)
        self.assertEqual(code,1);self.assertIn('legacy model',status['message'])

    def test_combined_reference_and_report_stages(self):
        calls=[];preview=self.root/'reference';workflow.write(preview/'playback.json',dict(status='complete'))
        def verify(*args):calls.append('check');return dict(states=[0,1])
        def reference(*args):calls.append('reference');return preview
        with patch('archive_preview.verify_batch',side_effect=verify),patch('archive_preview.export_reference',side_effect=reference):
            code,status=self.invoke('reference_check')
        self.assertEqual(code,0,status);self.assertEqual(calls,['check','reference'])
        meta=workflow.read(self.workspace/'workflow.json');meta['artifacts']['full']=str(self.root/'full');meta['quality_verdict']='budget_exhausted_unmet';workflow.write(self.workspace/'workflow.json',meta)
        calls=[]
        with patch('train.evaluate',side_effect=lambda a:calls.append('evaluate')),patch('train.export',side_effect=lambda a:calls.append('export')):
            code,status=self.invoke('report_and_export')
        self.assertEqual(code,0,status);self.assertEqual(calls,['evaluate','export']);self.assertEqual(status['status'],'quality_unmet')

    def test_workbench_screen_settings_reach_training_worker(self):
        reference=self.root/'reference';workflow.write(reference/'playback.json',{'status':'complete'})
        workflow.write(self.batch/'batch.json',{'states':[0,1]})
        workflow.write(self.workspace/'workflow.json',dict(batch=str(self.batch),batch_md5=data.md5(self.batch/'batch.json'),
            artifacts={'reference':str(reference)},reference_review={'playback_md5':data.md5(reference/'playback.json')}))
        plan=self.root/'plan.json';workflow.write(plan,dict(geometry_dataset='fixture'))
        fake=SimpleNamespace(meta={'batch_md5':data.md5(self.batch/'batch.json')})
        def prepare(batch,out):workflow.write(out/'prepared.json',{'fixture':True})
        def train(args):
            self.assertEqual(args.screen_policy,'aligned');self.assertEqual(args.detail_reference_run,'detail')
            self.assertEqual(args.loss_calibration_run,'calibration');self.assertEqual(args.screen_loss_weight,.75)
            workflow.write(Path(args.output)/'config.json',{'smoke_passed':args.smoke})
        settings=dict(progressive_supervision=True,independent_state_slices=True,quality_driven=True,
            screen_policy='aligned',detail_reference_run='detail',loss_calibration_run='calibration',screen_loss_weight=.75)
        with patch('data.prepare',side_effect=prepare),patch('data.Prepared',return_value=fake),patch('train.training',side_effect=train),patch('train.evaluate'),patch('train.export'):
            code,status=self.invoke('pipeline',quality_plan=str(plan),settings=settings)
        self.assertEqual(code,0,status)

    def test_live_progress_metrics_and_errors_are_mirrored(self):
        output=io.StringIO();errors=io.StringIO()
        def verify(*args):
            runtime.progress(1,2,'Converting mapping 1/2')
            print('STEP step=100 loss=0.012 rgb_mae=0.0005',flush=True)
            print('diagnostic stderr',file=sys.stderr,flush=True)
            raise ValueError('mirrored failure')
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(errors),patch('archive_preview.verify_batch',side_effect=verify):
            code,status=self.invoke('check')
        self.assertEqual(code,1)
        log=(self.root/'job1/worker.log').read_text(encoding='utf-8')
        for token in ['Loading training environment','STEP step=100 loss=0.012 rgb_mae=0.0005','check/failed']:
            self.assertIn(token,output.getvalue());self.assertIn(token,log)
        for token in ['diagnostic stderr','Traceback','mirrored failure']:
            self.assertIn(token,errors.getvalue());self.assertIn(token,log)

    def test_closed_console_keeps_file_logging(self):
        console=io.StringIO();console.close();log=io.StringIO()
        stream=Tee(console,log);stream.write('still saved\n');stream.flush()
        self.assertEqual(log.getvalue(),'still saved\n')

    @unittest.skipUnless(os.name=='nt','Windows detached-console integration')
    def test_detached_hidden_launch_displays_utf8_console(self):
        # Reproduce UE DETACHED_PROCESS + SW_HIDE without launching training.
        code=r'''
import sys,json,ctypes,contextlib
from pathlib import Path
from console_log import open_console,Tee
owned=open_console();k=ctypes.WinDLL('kernel32',use_last_error=True)
k.GetConsoleWindow.restype=ctypes.c_void_p;k.GetStdHandle.restype=ctypes.c_void_p
u=ctypes.WinDLL('user32');u.IsWindowVisible.argtypes=[ctypes.c_void_p]
with open(sys.argv[2],'w',encoding='utf-8') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)):
    print('GI 日志测试: step=100 loss=0.012',flush=True)
class Coord(ctypes.Structure):_fields_=[('x',ctypes.c_short),('y',ctypes.c_short)]
k.ReadConsoleOutputCharacterW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint32,Coord,ctypes.POINTER(ctypes.c_uint32)]
buffer=ctypes.create_unicode_buffer(4097);count=ctypes.c_uint32()
ok=k.ReadConsoleOutputCharacterW(k.GetStdHandle(-11),buffer,4096,Coord(0,0),ctypes.byref(count))
Path(sys.argv[1]).write_text(json.dumps(dict(owned=owned,visible=bool(u.IsWindowVisible(k.GetConsoleWindow())),read=bool(ok),text=buffer.value)),encoding='utf-8')
'''
        result=self.root/'console.json';log=self.root/'console.log'
        startup=subprocess.STARTUPINFO();startup.dwFlags=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
        p=subprocess.Popen([sys.executable,'-u','-c',code,str(result),str(log)],cwd=Path(__file__).parent,creationflags=subprocess.DETACHED_PROCESS,startupinfo=startup)
        try:self.assertEqual(p.wait(timeout=20),0)
        finally:
            if p.poll() is None:p.terminate();p.wait(timeout=5)
        x=json.loads(result.read_text(encoding='utf-8'));self.assertTrue(x['owned']);self.assertTrue(x['read'])
        # Hosted Windows runners have no interactive desktop; still verify console I/O and the UTF-8 file log.
        if os.environ.get('GITHUB_ACTIONS')!='true':self.assertTrue(x['visible'])
        self.assertIn('GI 日志测试: step=100 loss=0.012',x['text'])
        self.assertIn('GI 日志测试: step=100 loss=0.012',log.read_text(encoding='utf-8'))

if __name__=='__main__':unittest.main()
