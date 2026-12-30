"""Add the D13 selectable detector without replacing current website files."""
from datetime import datetime
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANT_TUPLE = re.compile(
    r"(?P<prefix>\b(?:detector_variant|variant)\s+not\s+in\s*\()"
    r"(?P<items>\s*['\"]high['\"]\s*,\s*['\"]320['\"]\s*,\s*['\"]ssdlite['\"]\s*,?\s*)\)"
)
HEALTH = re.compile(
    r"(detector_variants\s*=\s*\[\s*['\"]high['\"]\s*,\s*['\"]320['\"]\s*,\s*['\"]ssdlite['\"]\s*)\]"
)
FACTORY = "def make_detector(variant, device):"
FACTORY_HOOK = (
    "\n    if variant == 'high_tiled':\n"
    "        from vision.detection.enhanced_detection import make_enhanced_detector\n"
    "        return make_enhanced_detector(device)"
)
OPTION = re.compile(r'(<option\s+value=["\']high["\'][^>]*>[^<]*</option>)')
NEW_OPTION = '<option value="high_tiled">Faster R-CNN enhanced (tiled, slower)</option>'


def add_validation(text):
    text, count = VARIANT_TUPLE.subn(
        lambda m: m["prefix"] + m["items"].rstrip().rstrip(",") + ", 'high_tiled')",
        text,
    )
    if not count and not re.search(r"(?:detector_variant|variant)\s+not\s+in[^\n]*high_tiled", text):
        raise ValueError("Detector validation anchor not found.")
    return text


def patch_pipeline(text):
    text = add_validation(text)
    if FACTORY_HOOK not in text:
        if text.count(FACTORY) != 1:
            raise ValueError("Detector factory anchor not found or ambiguous.")
        text = text.replace(FACTORY, FACTORY + FACTORY_HOOK, 1)
    return text


def patch_backend(text):
    text = add_validation(text)
    text = HEALTH.sub(r"\1, 'high_tiled']", text)
    if not re.search(r"detector_variants\s*=\s*\[[^\]]*high_tiled", text):
        raise ValueError("Health detector list not found.")
    return text


def patch_frontend(text):
    if NEW_OPTION in text:
        return text
    if len(OPTION.findall(text)) != 1:
        raise ValueError("Expected exactly one existing high detector option.")
    return OPTION.sub(lambda m: m[1] + NEW_OPTION, text, count=1)


def install(root=ROOT):
    edits = {
        "vision/pipeline/adaptive_vision.py": patch_pipeline,
        "backend/phase2_api.py": patch_backend,
        "frontend/src/App.jsx": patch_frontend,
    }
    pending = []
    # Validate *all* changes before writing any source.
    for relative, patch in edits.items():
        path = root / relative
        original = path.read_bytes()
        bom = original.startswith(b"\xef\xbb\xbf")
        text = original.decode("utf-8-sig")
        # Normalize newlines only in memory; preserve the original style on disk.
        windows = "\r\n" in text
        normalized = text.replace("\r\n", "\n")
        try:
            changed = patch(normalized)
        except ValueError as exc:
            raise ValueError(f"{relative}: {exc}") from exc
        if path.suffix == ".py":
            compile(changed, str(path), "exec")
        if changed != normalized:
            output = changed.replace("\n", "\r\n") if windows else changed
            pending.append((relative, path, original, output.encode("utf-8-sig" if bom else "utf-8")))
    if not pending:
        print("D13 already installed.")
        return
    backup = root / "outputs" / "d13_install_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for relative, path, original, new in pending:
        saved = backup / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, saved)
    try:
        for relative, path, original, new in pending:
            path.write_bytes(new)
    except OSError:
        for relative, path, original, new in pending:
            path.write_bytes(original)
        raise
    print("D13 installed. Original source backup:", backup)
    print("Before/after output and default detector remain unchanged.")


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError, SyntaxError) as exc:
        print("D13 install stopped:", exc, file=sys.stderr)
        print("Do not manually overwrite sources; share the error.", file=sys.stderr)
        sys.exit(1)
