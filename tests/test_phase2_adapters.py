import pytest
import torch
from torch import nn
from PIL import Image
from vision.deraining import phase2_adapters as a

class Identity(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
    def forward(self,x):
        return (x,[]) if self.kind=='prenet' else x

@pytest.mark.parametrize('kind',['prenet','restormer'])
@pytest.mark.parametrize('shape',[(65,97),(13,17),(128,128)])
def test_identity(kind,shape):
    x=torch.rand(1,3,*shape)
    y,n=a.restore_tiles(Identity(kind).eval(),x,'cpu',kind,64,32)
    assert y.shape==x.shape
    assert torch.allclose(x,y,atol=1e-6)
    assert n>=1

def test_invalid_config():
    with pytest.raises(ValueError):
        a.restore_tiles(Identity('prenet').eval(),torch.rand(1,3,32,32),'cpu','prenet',64,64)

def test_lifecycle(monkeypatch):
    monkeypatch.setattr(a.prenet_adapter,'load_prenet',lambda *args: (Identity('prenet').eval(),torch.device('cpu')))
    r=a.LegacyRestorer('prenet','cpu')
    assert not r.is_loaded
    with r:
        assert r.is_loaded
        assert r.load()==0
        image=Image.new('RGB',(73,81),(12,100,240))
        out=r.restore(image)
        assert out['image'].tobytes()==image.tobytes()
    assert not r.is_loaded
