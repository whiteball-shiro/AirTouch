"""Assemble a standalone source tree without touching the installed application."""
import argparse
import json
import secrets
import shutil
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def prepare(out, camera, bridge):
    out.mkdir(parents=True, exist_ok=False)
    for directory in [ROOT, ROOT / 'integrated/overrides']:
        for src in (directory / 'src').rglob('*.py'):
            dest = out / src.relative_to(directory)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
    for folder in ['integrated','route_c']:
        for src in (ROOT / folder).glob('*.py'):
            shutil.copyfile(src, out / src.name)
    config = json.loads((ROOT / 'integrated/defaults.json').read_text(encoding='utf-8'))
    config['camera']['index'] = camera
    config['action']['dry_run'] = False
    (out/'config.json').write_text(json.dumps(config, indent=2),encoding='utf-8')
    model = ROOT / 'models/hand_landmarker.task'
    if model.exists():
        (out/'models').mkdir()
        shutil.copyfile(model,out/'models'/model.name)
    else:
        print('No model. Follow README and put hand_landmarker.task in build/desktop/models before launch.')
    if bridge:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port = sock.getsockname()[1]
        link = dict(port=port,key=secrets.token_hex(24),path='/'+secrets.token_hex(16))
        (out/'link.json').write_text(json.dumps(link), encoding='utf-8')
        q = out/'qml'
        q.mkdir()
        for name in ['route_c/NativeNavigator.qml','integrated/ModeLink.qml','route_c/RowIdentity.qml','route_c/FolderTarget.js']:
            shutil.copyfile(ROOT/name, q/Path(name).name)
        entry=(ROOT/'integrated/ModeLauncher.qml.in').read_text(encoding='utf-8')
        entry=entry.replace('__ENDPOINT__',f"ws://127.0.0.1:{port}"+link['path']).replace('__SESSION_KEY__',link['key'])
        (q/'ThemeLauncher.qml').write_text(entry,encoding='utf-8')
    print('Prepared',out)

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--camera',type=int,default=0)
    ap.add_argument('--bridge',action='store_true',help='Stage private QML host adapter and localhost settings')
    args=ap.parse_args()
    prepare(ROOT/'build/desktop',args.camera,args.bridge)
