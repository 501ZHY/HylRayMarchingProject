"""Live console output plus durable UTF-8 logs, including detached UE launches."""
import os
import sys


class Tee:
    def __init__(self,console,log):
        self.console=console;self.log=log
        self.encoding=getattr(console,'encoding',None) or 'utf-8'
    def write(self,text):
        self.log.write(text);self.log.flush()
        if self.console is not None:
            try:self.console.write(text);self.console.flush()
            except (OSError,ValueError,UnicodeError):pass
        return len(text)
    def flush(self):
        self.log.flush()
        if self.console is not None:
            try:self.console.flush()
            except (OSError,ValueError):pass
    def isatty(self):return False


def open_console():
    """UE currently starts python with DETACHED_PROCESS; allocate its own console.

    No shell command is involved. The venv launcher may have already allocated
    a console for its child, so also make an existing hidden console visible.
    Return whether an interactive console is available.
    """
    if os.name!='nt':return False
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetConsoleWindow.restype=ctypes.c_void_p
    if not kernel.GetConsoleWindow() and not kernel.AllocConsole():return False
    kernel.SetConsoleOutputCP(65001);kernel.SetConsoleCP(65001)
    kernel.SetConsoleTitleW.argtypes=[ctypes.c_wchar_p]
    kernel.SetConsoleTitleW('GI 工作台 — 转换 / 训练日志')
    sys.stdout=open('CONOUT$','w',encoding='utf-8',errors='replace',buffering=1)
    sys.stderr=sys.stdout
    sys.stdin=open('CONIN$','r',encoding='utf-8',errors='replace')
    # STARTUPINFO from UE requests a hidden process; explicitly show our new console.
    window=kernel.GetConsoleWindow()
    if window:
        user=ctypes.WinDLL('user32',use_last_error=True)
        user.ShowWindow.argtypes=[ctypes.c_void_p,ctypes.c_int]
        user.ShowWindow(window,5)
    return True


def wait_for_close():
    try:input('\n任务已结束。按 Enter 退出日志进程。\n')
    except (EOFError,KeyboardInterrupt,OSError):pass


def follow_job(directory):
    """Read-only companion for a worker that was started before live logging existed."""
    import codecs,json,time
    from pathlib import Path
    root=Path(directory);offset=0;last='';decoder=codecs.getincrementaldecoder('utf-8')('replace')
    print('只读日志窗口：关闭本窗口不会停止采集或训练。\n'+str(root),flush=True)
    while True:
        try:
            with open(root/'worker.log','rb') as f:
                if f.seek(0,2)<offset:offset=0;decoder.reset()
                f.seek(offset);block=f.read();offset=f.tell()
            if block:print(decoder.decode(block),end='',flush=True)
        except FileNotFoundError:pass
        try:
            status=json.loads((root/'status.json').read_text(encoding='utf-8-sig'))
            line=f'[{status["stage"]}/{status["status"]}] {100*status.get("fraction",0):.2f}% | {status.get("message","")}'
            if line!=last:print('\n'+line,flush=True);last=line
            if status['status']!='running':return
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(2)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--follow-job',required=True);args=parser.parse_args()
    has_console=open_console()
    try:follow_job(args.follow_job)
    except KeyboardInterrupt:pass
    if has_console:wait_for_close()
