"""Add the D14 third image view without editing backend or detector settings."""
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
IMPORT="import OriginalDetectionOverlay from './OriginalDetectionOverlay.jsx';"
CALL=re.compile(r"<Detection\s+data=\{result\.detection\}\s+images=\{images\}\s*/>")
OVERLAY='<OriginalDetectionOverlay key={images?.restored} data={result.detection} images={images}/>'
def patch(text):
    if IMPORT in text and OVERLAY in text:
        return text
    if IMPORT in text or OVERLAY in text:
        raise ValueError('Partial D14 integration; share this error before editing files.')
    if len(CALL.findall(text))!=1:
        raise ValueError('Expected one image Detection component call; current App.jsx differs from archived source.')
    return IMPORT+'\n'+CALL.sub(lambda m:m[0]+OVERLAY,text,count=1)

def install(root=ROOT):
    path=root/'frontend/src/App.jsx'
    for name in ('OriginalDetectionOverlay.jsx','originalDetectionOverlay.mjs'):
        if not (path.parent/name).is_file():raise ValueError(f'Missing {name}; extract ZIP into project root.')
    raw=path.read_bytes()
    bom=raw.startswith(b'\xef\xbb\xbf'); text=raw.decode('utf-8-sig')
    normalized=text.replace('\r\n','\n'); new=patch(normalized)
    if new==normalized:
        print('D14 already installed.');return
    backup=root/'outputs/d14_install_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'frontend/src/App.jsx'
    backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,backup)
    new=new.replace('\n','\r\n') if '\r\n' in text else new
    try:path.write_bytes(new.encode('utf-8-sig' if bom else 'utf-8'))
    except OSError:
        path.write_bytes(raw);raise
    print('D14 installed. Original App.jsx backup:',backup)
    print('Before/after results, detector choices, backend and video unchanged.')
if __name__=='__main__':
    try:install()
    except (OSError,ValueError) as exc:
        print('D14 installation stopped:',exc,file=sys.stderr);sys.exit(1)
