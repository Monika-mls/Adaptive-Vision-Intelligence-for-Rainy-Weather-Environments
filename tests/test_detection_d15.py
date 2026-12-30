from phase2_checks.install_detection_d15 import (
    patch, OLD_IMPORT, NEW_IMPORT, NEW_PAIR,
)
PAIR='<Detection data={result.detection} images={images}/><OriginalDetectionOverlay key={images?.restored} data={result.detection} images={images}/>'
SOURCE=OLD_IMPORT+'\nfunction Metric(){}\nfunction Notice(){}\n'+PAIR+'\n<VideoDetection/>'

def test_patch_and_idempotence():
    updated=patch(SOURCE)
    assert NEW_IMPORT in updated and NEW_PAIR in updated
    assert OLD_IMPORT not in updated and PAIR not in updated
    assert '<VideoDetection/>' in updated
    assert patch(updated)==updated

def test_unsupported_source():
    for source in ('<Detection/>', SOURCE.replace('function Metric()', 'function Other()'),SOURCE+PAIR):
        try:patch(source)
        except ValueError:pass
        else:raise AssertionError('Unexpected installation on unsupported source')
