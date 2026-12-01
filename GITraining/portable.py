"""Portable CLI. Use --help for workflow, migration and environment examples."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,epilog="""
Examples (after bootstrap.py):
  python GITraining/portable.py --device cpu selfcheck
  python GITraining/portable.py --device cuda workflow --request /data/job/request.json --no-console
  python GITraining/portable.py --path-map /data/path_map.json evaluate --run /data/run
  python GITraining/portable.py train --help

Path map JSON example:
  {"D:/HylProject/HylP_RayMarching": "/Users/me/HylRayMarchingProject"}
Copy the batch/captures, prepared/shared arrays, camera plan, reference and model
run directories with the same relative layout. Mapping is applied in memory;
original manifests and MD5 checks remain intact. Git contains code, not datasets
or trained weights. Only load checkpoints from trusted sources.

The UE workbench recipe is selected by a saved workflow request, including its
ui_profile and settings. Reuse that request on the other machine (map its paths).
The lower-level train command does NOT implicitly select the workbench B recipe.
Mac CPU training/evaluation is supported by this runner; MPS is not certified.
UE capture still requires the matching custom engine and the original assets.
""")
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--path-map',type=Path)
    p.add_argument('action',choices=['prepare','train','evaluate','export','workflow','selfcheck'])
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    args=p.parse_args()
    os.environ['GI_DEVICE']=args.device
    if args.path_map:
        if not args.path_map.is_file():p.error('Path map file does not exist')
        os.environ['GI_PATH_MAP']=str(args.path_map.resolve())
    script=args.action if args.action in ('workflow','selfcheck') else 'train'
    sys.argv=[script+'.py']+([] if script!='train' else [args.action])+args.arguments
    runpy.run_path(str(Path(__file__).with_name(script+'.py')),run_name='__main__')


if __name__=='__main__':main()
