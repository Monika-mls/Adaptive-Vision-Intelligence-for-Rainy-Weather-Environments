"""Replace D14's three image views with two, preserving existing app logic."""
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
OLD_IMPORT="import OriginalDetectionOverlay from './OriginalDetectionOverlay.jsx';"
NEW_IMPORT="import OriginalDetectionPair from './OriginalDetectionPair.jsx';"
OLD_PAIR=re.compile(
    r'<Detection\s+data=\{result\.detection\}\s+images=\{images\}\s*/>\s*'
    r'<OriginalDetectionOverlay\s+key=\{images\?\.restored\}\s+data=\{result\.detection\}\s+images=\{images\}\s*/>'
)
NEW_PAIR='<OriginalDetectionPair key={images?.restored} data={result.detection} images={images} Metric={Metric} Notice={Notice}/>'
def patch(text):
    if NEW_IMPORT in text and NEW_PAIR in text:
        return text
    if NEW_IMPORT in text or NEW_PAIR in text:
        raise ValueError('Partial D15 installation; share this error before editing.')
    if text.count(OLD_IMPORT)!=1 or len(OLD_PAIR.findall(text))!=1:
        raise ValueError('Expected the installed D14 image comparison. App.jsx differs; share this error.')
    if not re.search(r'\bfunction Metric\s*\(',text) or not re.search(r'\bfunction Notice\s*\(',text):
        raise ValueError('Existing metric or notice component not found.')
    return OLD_PAIR.sub(NEW_PAIR,text.replace(OLD_IMPORT,NEW_IMPORT,1),count=1)

def install(root=ROOT):
    path=root/'frontend/src/App.jsx'
    for name in ('OriginalDetectionPair.jsx','originalDetectionOverlay.mjs'):
        if not (path.parent/name).is_file():
            raise ValueError(f'Missing {name}; ensure D14 is installed and the D15 ZIP is extracted into the project root.')
    raw=path.read_bytes()
    bom=raw.startswith(b'\xef\xbb\xbf')
    text=raw.decode('utf-8-sig')
    normalized=text.replace('\r\n','\n')
    new=patch(normalized)
    if new==normalized:
        print('D15 already installed.');return
    backup=root/'outputs/d15_install_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/'frontend/src/App.jsx'
    backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,backup)
    if '\r\n' in text:new=new.replace('\n','\r\n')
    try:path.write_bytes(new.encode('utf-8-sig' if bom else 'utf-8'))
    except OSError:
        path.write_bytes(raw);raise
    print('D15 installed. Original App.jsx backup:',backup)
    print('Two annotated images; actual detector metrics remain available. No backend or video changes.')
if __name__=='__main__':
    try:install()
    except (OSError,ValueError) as exc:
        print('D15 installation stopped:',exc,file=sys.stderr);sys.exit(1)
