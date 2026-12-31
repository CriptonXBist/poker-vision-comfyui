"""Install into an existing local ComfyUI tree. Refuse to overwrite different files."""
from pathlib import Path
import shutil
import argparse

BASE=Path(__file__).resolve().parent


def install(root):
    root=Path(root).resolve()
    if not (root/'main.py').is_file() or not (root/'custom_nodes').is_dir():
        raise ValueError('Specify the ComfyUI directory containing main.py and custom_nodes')
    pairs=[]
    for src in (BASE/'custom_nodes/poker_vision').glob('*'):
        if src.is_file() and src.suffix in ('.npz','.png','.py'):
            pairs.append((src,root/'custom_nodes/poker_vision'/src.name))
    for src in (BASE/'input').glob('pv_*.png'):
        pairs.append((src,root/'input'/src.name))
    for src in (BASE/'workflows').glob('*.json'):
        if '.api.' not in src.name:
            pairs.append((src,root/'user/default/workflows/PokerVision'/src.name))
    for src,dst in pairs:
        if dst.exists() and dst.read_bytes()!=src.read_bytes():
            raise FileExistsError('Different file already exists. Save or move it first: '+str(dst))
    for src,dst in pairs:
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            shutil.copyfile(src,dst)
    print('Poker Vision:',len(pairs),'files installed/verified. Restart ComfyUI.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('comfy_root',type=Path)
    install(p.parse_args().comfy_root)
