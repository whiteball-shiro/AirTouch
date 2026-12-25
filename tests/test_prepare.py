"""Offline packaging checks. Never start a camera, input hook or server."""
from prepare import prepare
from pathlib import Path
import subprocess
import sys
import json

def test_isolated_desktop(tmp_path):
    dest = tmp_path/'standalone'
    prepare(dest, 2, False)
    assert not (dest/'link.json').exists()
    assert json.loads((dest/'config.json').read_text())['camera']['index']==2
    for arg,expected in [([], 'requires --enable-input'), (['--check'],'configuration OK')]:
        proc = subprocess.run([sys.executable,'-B',str(dest/'desktop.py'),*arg],
            capture_output=True, text=True, timeout=45)
        assert expected in (proc.stdout + proc.stderr), proc.stderr
        assert (proc.returncode == 0) == bool(arg)

def test_private_bridge_files(tmp_path):
    keys = set()
    for name in ('first','second'):
        dest=tmp_path/name
        prepare(dest, 0, True)
        link=json.loads((dest/'link.json').read_text())
        template=(dest/'qml/ThemeLauncher.qml').read_text(encoding='utf-8')
        assert link['key'] in template and link['path'] in template
        assert 'ws://127.0.0.1:' in template
        keys.add(link['key'])
    assert len(keys)==2
