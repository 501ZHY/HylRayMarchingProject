"""File-based UE workbench worker. New attempt directories preserve every prior run."""
import argparse,contextlib,json,os,sys,time,traceback,uuid
from pathlib import Path
from types import SimpleNamespace
from console_log import Tee,open_console,wait_for_close
from runtime import replace_retry
from platform_runtime import FileLock, Timeout, remap_paths
# Avoid excessive BLAS worker threads while computing per-mapping CPU metrics.
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')


def read(p):return remap_paths(json.loads(Path(p).read_text(encoding='utf-8-sig')))
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');replace_retry(tmp,p)


def run(request_path):
    job=Path(request_path).resolve().parent
    with open(job/'worker.log','w',encoding='utf-8',buffering=1) as logfile,contextlib.redirect_stdout(Tee(sys.stdout,logfile)),contextlib.redirect_stderr(Tee(sys.stderr,logfile)):
        print('GI WORKFLOW | Log: '+str(job/'worker.log'),flush=True)
        print('运行中请使用 GI 工作台的停止按钮；直接关闭命令窗口会结束该进程。',flush=True)
        try:return _run(request_path)
        except BaseException as exc:
            traceback.print_exc()
            write(job/'status.json',dict(status='failed',stage='startup',fraction=0.,message=str(exc),pid=os.getpid(),log=str(job/'worker.log')))
            return 1


def _run(request_path):
    request_path=Path(request_path);q=read(request_path);workspace=Path(q['workspace']).resolve();workspace.mkdir(parents=True,exist_ok=True)
    job=request_path.parent;status={'status':'running','stage':q['stage'],'fraction':0.,'message':'Starting Python worker','pid':os.getpid(),'log':str(job/'worker.log'),'job_directory':str(job)}
    last_print=0.;last_phase=None;started=time.monotonic()
    def update(current=0,total=0,message=''):
        nonlocal last_print,last_phase
        status.update(fraction=current/total if total else 0.,message=message,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write(job/'status.json',status)
        now=time.monotonic();phase=(status['stage'],status['status'])
        if message and (phase!=last_phase or now-last_print>=2. or (total>0 and current==total)):
            count=f'{100*current/total:6.2f}% ({current}/{total})' if total else '--'
            print(f'[{time.strftime("%H:%M:%S")}] [{status["stage"]}/{status["status"]}] {count} | elapsed {now-started:.0f}s | {message}',flush=True)
            last_print=now;last_phase=phase
    update(message='Loading training environment')
    lock=workspace/'worker.lock'
    lock_handle=FileLock(str(lock),timeout=0)
    try:lock_handle.acquire()
    except Timeout:
        status['status']='failed';update(message='This workspace is locked by another/unfinished worker. Resume that job or use a new workspace.');return 1
    try:
        with contextlib.nullcontext():
            import runtime
            runtime.configure(update,job/'cancel.flag')
            from data import md5,Prepared,prepare
            from archive_preview import verify_batch,export_reference
            from train import training,evaluate,export
            batch=Path(q['batch']).resolve();batch_hash=md5(batch/'batch.json');metadata_path=workspace/'workflow.json'
            metadata=read(metadata_path) if metadata_path.exists() else {'schema_version':1,'batch':str(batch),'batch_md5':batch_hash,'artifacts':{}}
            if metadata['batch_md5']!=batch_hash or Path(metadata['batch']).resolve()!=batch:raise ValueError('Workspace belongs to another/changed batch; choose a new workspace')
            artifacts=metadata['artifacts'];settings=q.get('settings',{})
            defaults=dict(architecture='ndgi',protocol='reconstruction',smoke_steps=3000,joint_steps=20000,min_joint_steps=10000,fine_tune_steps=1000,joint_patience=6,joint_min_improvement=.005,batch_size=8192,ndgi_width=16,seed=2026)
            defaults.update(settings);settings=defaults
            # B is the approved development baseline; explicit experiments retain their settings.
            if q.get('ui_profile')=='shared_static_v1':
                settings.setdefault('shared_revision','supervised')
                settings.setdefault('rgb_only',True)
                baseline_path=Path(__file__).with_name('active_baseline.json')
                if baseline_path.is_file():
                    active=read(baseline_path)
                    if active.get('batch_md5')==batch_hash:
                        metadata['comparison_baseline']=active['run_directory']
                        metadata['comparison_baseline_identity']=active
            if settings.get('progressive_supervision',False):settings['detail_optimization']=True
            print('WORKFLOW_REQUEST '+json.dumps(q,ensure_ascii=False),flush=True)
            if settings['architecture'] not in ('mlp','ndgi','shared_light') or settings['protocol'] not in ('heldout','reconstruction'):raise ValueError('Unknown training profile')
            if settings['architecture']=='ndgi' and settings['protocol']!='reconstruction':raise ValueError('Random-state NDGI supports known-state reconstruction only')
            if settings['architecture']=='shared_light' and settings['protocol']!='heldout':raise ValueError('Shared-light model requires a held-out lighting split')
            if q.get('ui_profile')=='shared_static_v1':
                if settings['architecture']!='shared_light' or settings['protocol']!='heldout' or not settings.get('quality_driven'):
                    raise ValueError('Shared static workbench requires shared_light / heldout / quality-driven training')
                if any(settings.get(k,False) for k in ('independent_state_slices','progressive_supervision','detail_optimization')):
                    raise ValueError('Legacy experiment options cannot be used by the shared static workbench')
                for key in ('smoke','full'):
                    previous=Path(artifacts.get(key,''))/'config.json'
                    if previous.is_file() and read(previous).get('architecture')!='shared_light':
                        raise ValueError('Workspace contains a legacy model; create a new shared-light experiment')
            # The workbench's full quality-driven profile includes the accepted
            # train-only coverage/pair/acceptance recipe. Smoke still tests the
            # identical model/data contract on its small subset without cameras.
            aligned_shared = q.get('ui_profile')=='shared_static_v1'
            metadata['full_training_policy'] = ('shared_supervised_B_v1' if aligned_shared and settings.get('shared_revision')=='supervised' else 'shared_acceptance_v1' if aligned_shared else 'explicit_script_profile')
            identity={k:settings[k] for k in ('architecture','protocol','ndgi_width','seed')}
            if settings.get('shared_revision','legacy')!='legacy':identity['shared_revision']=settings['shared_revision']
            if settings.get('rgb_only'):identity['rgb_only']=True
            if settings.get('physical_light_inputs'):identity['physical_light_inputs']=1
            if settings.get('independent_state_slices',False):identity['independent_state_slices']=True
            if settings.get('detail_optimization',False):identity['detail_optimization']=3
            if settings.get('progressive_supervision',False):identity['progressive_supervision']=2
            if settings.get('progressive_supervision',False) and settings.get('screen_policy','legacy')!='legacy':
                identity['screen_policy']=settings['screen_policy']
            def save():write(metadata_path,metadata)
            def fresh(name):return workspace/(name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
            def get_prepared():
                p=Path(artifacts.get('prepared',q.get('prepared','')))
                if not (p/'prepared.json').exists():raise ValueError('Convert training data first, or select a valid existing prepared directory')
                data=Prepared(p)
                if data.meta['batch_md5']!=batch_hash:raise ValueError('Prepared data belongs to another batch')
                artifacts['prepared']=str(p.resolve());save();return p
            def get_shared():
                from shared_inputs import prepare_shared,SharedInputs,readiness
                data=Prepared(get_prepared());p=Path(artifacts['shared_inputs']) if artifacts.get('shared_inputs') else fresh('SharedInputs')
                native=q.get('native_light_inputs') if settings.get('physical_light_inputs') else None
                if settings.get('physical_light_inputs') and not native:raise ValueError('UE native light input export required')
                if (p/'shared.json').is_file() and ((read(p/'shared.json').get('schema_version')==3)!=bool(native)):p=fresh('SharedInputs')
                if native:prepare_shared(data,p,native)
                else:prepare_shared(data,p)
                inputs=SharedInputs(data,p)
                result=readiness(data,inputs,p/'readiness.json')
                artifacts['shared_inputs']=str(p);metadata['shared_readiness']=result;save()
                return p
            def train_args(out,smoke):
                is_ndgi=settings['architecture']=='ndgi';fine=min(500,settings['smoke_steps']//3) if smoke else settings['fine_tune_steps']
                quality=bool(settings.get('quality_driven',False) and not smoke)
                slices=max(2,len(read(batch/'batch.json')['states'])) if settings.get('independent_state_slices',False) and is_ndgi else None
                plan=q.get('quality_plan') if quality else None
                if quality and (not plan or not Path(plan).is_file()):raise ValueError('Save fixed cameras and quality thresholds in the playback page before quality-driven training')
                if aligned_shared and quality and not any(v.get('role','train')=='train' for v in read(Path(plan)).get('views',[])):
                    raise ValueError('混合采样需要至少一个训练相机；当前只有验证相机。相机角色与灯光状态的训练/验证划分相互独立，请保存训练相机后重试。')
                geometry=settings.get('detail_geometry')
                if settings.get('detail_optimization',False) and not geometry:
                    saved_plan=q.get('quality_plan')
                    if saved_plan and Path(saved_plan).is_file():geometry=read(saved_plan)['geometry_dataset']
                    else:
                        reference=Path(artifacts.get('reference',''))/'playback.json'
                        if reference.is_file():geometry=read(reference)['states'][0]['dataset_directory']
                return SimpleNamespace(data=str(get_prepared()),output=str(out),architecture=settings['architecture'],protocol=settings['protocol'],smoke=smoke,
                    residual_base=not smoke and settings['architecture']=='mlp',steps=settings['smoke_steps'] if smoke else int(settings.get('quality_max_steps',100000)) if quality else settings['joint_steps']+(fine if is_ndgi else 0),
                    fine_tune_steps=fine,min_joint_steps=0 if smoke or not is_ndgi else settings['min_joint_steps'],joint_patience=settings['joint_patience'],joint_min_improvement=settings['joint_min_improvement'],
                    batch_size=min(4096,settings['batch_size']) if smoke else settings['batch_size'],seed=settings['seed'],lr=float(settings.get('learning_rate',.001)),width=128,ndgi_width=settings['ndgi_width'],
                    tile_size=128,temporal_2d=slices or 24,temporal_3d=slices or 12,no_block_simulation=False,evaluate_every=250 if smoke else 500,
                    quality_plan=plan,quality_every=int(settings.get('quality_every',1000)),
                    shared_revision=settings.get('shared_revision','legacy'),rgb_only=bool(settings.get('rgb_only',False)),
                    shared_fit=bool(aligned_shared and quality),shared_pair=bool(aligned_shared and quality),shared_acceptance_loss=bool(aligned_shared and quality),
                    detail_optimization=bool(settings.get('detail_optimization',False)),
                    progressive_supervision=bool(settings.get('progressive_supervision',False)),
                    screen_policy=settings.get('screen_policy','legacy') if settings.get('progressive_supervision',False) else 'legacy',
                    detail_reference_run=settings.get('detail_reference_run'),screen_loss_weight=float(settings.get('screen_loss_weight',1.)),
                    loss_calibration_run=settings.get('loss_calibration_run'),
                    quality_reference_run=None if smoke else settings.get('quality_reference_run'),
                    shared_input_dir=str(get_shared()) if settings['architecture']=='shared_light' else None,
                    native_light_inputs=q.get('native_light_inputs') if settings.get('physical_light_inputs') else None,
                    detail_geometry=geometry,resume_run=None if smoke else q.get('resume_run'),refine=bool(q.get('refine',False) and not smoke))
            def require_review():
                review=metadata.get('reference_review',{})
                preview=Path(artifacts.get('reference',''))/'playback.json'
                if not preview.exists() or review.get('playback_md5')!=md5(preview):raise ValueError('Load the reference replay and confirm the representative-state review before training')
            def stage(name):
                print('STAGE_START '+name,flush=True)
                status['stage']=name;update(message='Starting '+name);runtime.progress()
                if name=='check':
                    b=verify_batch(batch,True);metadata['verified_batch_md5']=batch_hash;metadata['state_count']=len(b['states']);save()
                elif name=='reference':
                    p=export_reference(batch,int(q.get('state_index',0)),fresh('Reference'));artifacts['reference']=str(p);metadata.pop('reference_review',None);save();status['playback']=str(p)
                elif name=='review':
                    p=Path(artifacts.get('reference',''))/'playback.json'
                    if not p.exists() or read(p)['status']!='complete':raise ValueError('Prepare and inspect a reference replay first')
                    metadata['reference_review']={'playback_md5':md5(p),'state_id':read(p)['states'][0]['state_id'],'confirmed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'scope':'User confirmed one representative state; not a claim that all seams or every state have been validated.'};save()
                elif name=='prepare':
                    if artifacts.get('prepared') or q.get('prepared'):
                        get_prepared();update(1,1,'Existing prepared data verified')
                    else:
                        p=fresh('Prepared');prepare(batch,p);artifacts['prepared']=str(p);save()
                    if settings['architecture']=='shared_light':get_shared()
                elif name=='shared_check':
                    get_shared();update(1,1,'Shared surface inputs ready; free-space and geometry-change references are separately required')
                elif name=='smoke':
                    require_review();p=fresh('Smoke');training(train_args(p,True));evaluate(SimpleNamespace(run=str(p)));export(SimpleNamespace(run=str(p)))
                    artifacts['smoke']=str(p);metadata['smoke_identity']=identity;metadata['smoke_prepared_md5']=md5(get_prepared()/'prepared.json');save();status['playback']=str(p)
                elif name=='full':
                    require_review();p=Path(artifacts.get('smoke',''))/'config.json'
                    if not q.get('refine',False) and (not p.exists() or not read(p).get('smoke_passed') or metadata.get('smoke_identity')!=identity or metadata.get('smoke_prepared_md5')!=md5(get_prepared()/'prepared.json')):raise ValueError('Run a successful small-scale test with the same model profile and prepared data first')
                    p=fresh('Full');training(train_args(p,False));artifacts['full']=str(p);artifacts.pop('evaluated',None);artifacts.pop('prediction',None);artifacts.pop('latest',None);artifacts.pop('comparison',None)
                    metadata['quality_verdict']=read(p/'config.json').get('quality_verdict','legacy_steps_no_image_gate');save()
                elif name=='evaluate':
                    if not artifacts.get('full'):raise ValueError('Train a full model first')
                    p=Path(artifacts['full']);evaluate(SimpleNamespace(run=str(p)))
                    if (p/'Latest/config.json').exists():evaluate(SimpleNamespace(run=str(p/'Latest')))
                    artifacts['evaluated']=str(p);save()
                elif name=='export':
                    if artifacts.get('evaluated')!=artifacts.get('full') or not artifacts.get('full'):raise ValueError('Evaluate the current full model first')
                    p=Path(artifacts['full']);export(SimpleNamespace(run=str(p)))
                    if (p/'Latest/evaluation.json').exists():
                        export(SimpleNamespace(run=str(p/'Latest')));artifacts['latest']=str(p/'Latest')
                    artifacts['prediction']=str(p);save();status['playback']=str(p)
                else:raise ValueError('Unknown workflow stage: '+name)
                update(1,1,name+' complete')
                print('STAGE_COMPLETE '+name+' '+json.dumps(artifacts,ensure_ascii=False),flush=True)
            if q['stage']=='reference_check':
                for name in ('check','reference'):stage(name)
            elif q['stage']=='train_and_export':
                require_review()
                for name in ('full','evaluate','export'):stage(name)
            elif q['stage']=='report_and_export':
                for name in ('evaluate','export'):stage(name)
            elif q['stage']=='pipeline':
                require_review()
                for name in ('prepare','smoke','full','evaluate','export'):stage(name)
            elif q['stage']=='resume_pipeline':
                require_review()
                if not q.get('resume_run'):raise ValueError('Resume pipeline requires a source checkpoint')
                for name in ('full','evaluate','export'):stage(name)
            else:stage(q['stage'])
            status.update(status='complete',artifacts=artifacts);message='Completed; see output paths and stage log'
            if q['stage'] in ('full','pipeline','resume_pipeline','train_and_export','report_and_export'):
                verdict=metadata.get('quality_verdict','legacy_steps_no_image_gate');status['quality_verdict']=verdict
                if verdict.startswith('train_only'):status['status']='train_only';message='仅训练集画质达标，留出验证集未达标。产物可用于诊断。'
                elif verdict not in ('validation_passed','known_reconstruction_passed','legacy_steps_no_image_gate'):
                    status['status']='quality_unmet';message='达到安全上限但未完成画质验收；不标记训练成功。产物可用于诊断。'
                else:message='Completed | '+verdict
            update(1,1,message)
            return 0
    except BaseException as exc:
        status['status']='cancelled' if type(exc).__name__ in ('Cancelled','KeyboardInterrupt') else 'failed'
        traceback.print_exc()
        update(message=str(exc));return 1
    finally:
        lock_handle.release()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True)
    parser.add_argument('--no-console',action='store_true',help='For automated/background callers; keep inherited streams and do not wait after completion')
    args=parser.parse_args();has_console=False if args.no_console else open_console()
    code=run(args.request)
    if has_console:wait_for_close()
    sys.exit(code)
