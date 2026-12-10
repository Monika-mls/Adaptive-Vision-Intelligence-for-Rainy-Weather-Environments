import pytest
import torch
from vision.severity_phase2.inference import SeverityPredictor


def test_initial_state():
    p=SeverityPredictor('cpu')
    assert p.model is None and p.checkpoint is None


def test_invalid_device():
    with pytest.raises(ValueError):
        SeverityPredictor('meta')


def test_unload():
    p=SeverityPredictor('cpu')
    p.model=torch.nn.Identity()
    p.checkpoint={}
    p.unload()
    assert p.model is None and p.checkpoint is None


def test_cached_load(monkeypatch):
    from vision.severity_phase2 import cache_finetuned_features as cache
    calls=[]
    def fake(device):
        calls.append(device)
        return torch.nn.Identity(), {}
    monkeypatch.setattr(cache,'load_finetuned_model',fake)
    with SeverityPredictor('cpu') as p:
        assert p.load()==0.0
        assert len(calls)==1
    assert p.model is None


@pytest.mark.parametrize('bad', [False, True])
def test_predict(monkeypatch, bad):

    from vision.severity import predict as preprocessing

    from vision.severity_phase2 import (
        cache_finetuned_features as cache
    )

    class Dummy(torch.nn.Module):

        def forward(self, batch):

            return (
                torch.tensor([[0., 1., 2., 3.]])
                if not bad
                else torch.zeros(1, 2)
            )

    monkeypatch.setattr(
        preprocessing,
        'preprocess_image',
        lambda path: (
            torch.zeros(1, 3, 224, 224),
            None
        )
    )

    monkeypatch.setattr(
        cache,
        'load_finetuned_model',
        lambda device: (
            Dummy().eval(),
            {}
        )
    )

    with SeverityPredictor('cpu') as p:

        if bad:

            with pytest.raises(RuntimeError):

                p.predict('dummy.png')

        else:

            result = p.predict('dummy.png')

            assert (
                result['decision']['policy']
                == 'original'
            )

            assert (
                result['decision']['predicted_severity']
                == 'Heavy'
            )

            assert (
                result['decision']['selected_model']
                == 'restormer'
            )