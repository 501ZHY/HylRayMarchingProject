"""Optional workflow progress/cancellation hooks; standalone CLI remains supported."""
import time
import os
from pathlib import Path

class Cancelled(RuntimeError):pass

def replace_retry(source,destination):
    """Windows readers may briefly deny deletion during atomic status replacement."""
    for attempt in range(80):
        try:
            os.replace(source,destination)
            return
        except PermissionError:
            if attempt==79:raise
            time.sleep(.05)

class JointPlateau:
    """Significant improvements accumulate against the last accepted best score."""
    def __init__(self,minimum,patience,relative):
        if minimum<0 or patience<1 or not 0<=relative<1:raise ValueError('Invalid plateau settings')
        self.minimum=minimum;self.patience=patience;self.relative=relative
        self.best=float('inf');self.stale=0
    def observe(self,step,score):
        if score<self.best*(1-self.relative):self.best=score;self.stale=0
        else:self.stale+=1
        return bool(self.minimum and step>=self.minimum and self.stale>=self.patience)

_callback=None
_cancel=None
_last=0.

def configure(callback=None,cancel=None):
    global _callback,_cancel,_last
    _callback=callback;_cancel=Path(cancel) if cancel else None;_last=0.

def progress(current=0,total=0,message=''):
    global _last
    if _cancel is not None and _cancel.exists():raise Cancelled('Cancelled at a safe checkpoint; partial output was retained.')
    now=time.monotonic()
    if _callback and (now-_last>.5 or current==total):
        _callback(current,total,message);_last=now
