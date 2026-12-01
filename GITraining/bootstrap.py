"""Create a local environment: python3 GITraining/bootstrap.py [--cuda]."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import venv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cuda',action='store_true',help='Use the original CUDA 12.1 / torch 2.5.1 build on Windows/Linux')
    args=p.parse_args()
    if not (3,10)<=sys.version_info[:2]<(3,13):p.error('Use Python 3.10, 3.11 or 3.12 (3.11 recommended)')
    if args.cuda and sys.platform=='darwin':p.error('CUDA is not available on macOS; omit --cuda')
    root=Path(__file__).resolve().parent.parent;environment=root/'.venv-gi'
    python=environment/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not python.exists():venv.EnvBuilder(with_pip=True).create(environment)
    requirements=Path(__file__).with_name('requirements-cuda.txt' if args.cuda else 'requirements.txt')
    subprocess.run([str(python),'-m','pip','install','-r',str(requirements)],check=True)
    subprocess.run([str(python),str(Path(__file__).with_name('portable.py')),'--device','cuda' if args.cuda else 'cpu','selfcheck'],check=True)
    print('Environment ready:',python,flush=True)
    print('Run portable.py --help for training and archive migration commands.',flush=True)


if __name__=='__main__':main()
