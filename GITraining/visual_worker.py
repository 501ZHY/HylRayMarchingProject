import argparse,contextlib,sys,time,traceback,os
from pathlib import Path
from console_log import Tee,open_console,wait_for_close
from data import read,write
from runtime import configure
from visual_quality import diagnose

def run(request):
    q=read(request);out=Path(q['output']);out.mkdir(parents=True,exist_ok=True)
    def progress(n=0,total=0,message=''):
        write(out/'status.json',dict(status='running',fraction=n/total if total else 0,message=message,pid=os.getpid()))
        print(message,flush=True)
    with open(out/'worker.log','w',encoding='utf-8',buffering=1) as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),contextlib.redirect_stderr(Tee(sys.stderr,f)):
        try:
            configure(progress,out/'cancel.flag');progress(message='Preparing fixed-camera diagnostics')
            diagnose(q['dataset'],q['plan'],out)
            write(out/'status.json',dict(status='complete',fraction=1,message='Fixed-camera comparison, regions and profiles ready'))
            print('COMPLETE '+str(out/'report.html'),flush=True);return 0
        except BaseException as e:
            traceback.print_exc();write(out/'status.json',dict(status='failed',fraction=0,message=str(e)));return 1
        finally:configure()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--no-console',action='store_true');a=p.parse_args()
    console=False if a.no_console else open_console();code=run(a.request)
    if console:wait_for_close()
    sys.exit(code)
