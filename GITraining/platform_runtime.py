"""Host portability only: never changes the model, sampling or acceptance policy."""
import json
import os
from pathlib import Path
from filelock import FileLock, Timeout


def resolve_device(requested=None):
    import torch
    name=requested or os.environ.get('GI_DEVICE','auto')
    if name=='auto':name='cuda' if torch.cuda.is_available() else 'cpu'
    if name not in ('cpu','cuda'):
        raise ValueError('GI_DEVICE/--device must be auto, cpu or cuda; MPS is not certified')
    if name=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was explicitly requested but is unavailable; select cpu or auto')
    return torch.device(name)


def cuda_rng_state(device):
    import torch
    return torch.cuda.get_rng_state(device) if device.type=='cuda' else None


def restore_cuda_rng(state,device):
    import torch
    if device.type=='cuda' and state is not None:
        if isinstance(state,torch.Tensor):torch.cuda.set_rng_state(state,device)
        else:torch.cuda.set_rng_state_all(state)


def remap_paths(value):
    """Resolve archived absolute paths in memory; do not rewrite signed manifests.

    GI_PATH_MAP is the filename of a JSON object mapping old directory prefixes
    to local directory prefixes. Longest prefix wins. Set it before starting a
    worker. Copy the referenced batch, captures, prepared arrays and runs first.
    """
    filename=os.environ.get('GI_PATH_MAP')
    if not filename:return value
    mappings=json.loads(Path(filename).read_text(encoding='utf-8-sig'))
    if not isinstance(mappings,dict) or any(not isinstance(k,str) or not k or not isinstance(v,str) or not v for k,v in mappings.items()):
        raise ValueError('GI_PATH_MAP must contain nonempty string directory-prefix pairs')
    def norm(s):return s.replace('\\','/').rstrip('/')
    entries=sorted(((norm(k),norm(v)) for k,v in mappings.items()),key=lambda pair:-len(pair[0]))
    def visit(obj):
        if isinstance(obj,dict):return {k:visit(v) for k,v in obj.items()}
        if isinstance(obj,list):return [visit(v) for v in obj]
        if isinstance(obj,str):
            p=norm(obj)
            for old,new in entries:
                # Windows drive roots are case-insensitive; POSIX roots are not.
                a,b=(p.casefold(),old.casefold()) if len(old)>1 and old[1]==':' else (p,old)
                if a==b or a.startswith(b+'/'):
                    suffix=p[len(old):].lstrip('/')
                    if '..' in suffix.split('/'):raise ValueError('Parent traversal in archived path')
                    return new+('/'+suffix if suffix else '')
        return obj
    return visit(value)
