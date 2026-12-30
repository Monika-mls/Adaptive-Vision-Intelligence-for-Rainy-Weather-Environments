import torch
from phase2_checks.train_restormer_pilot import patch_scores, score, configure, fingerprint


def test_identity_metrics():
    x=torch.zeros(1,3,16,16)
    mse,psnr,ssim=patch_scores(x,x)
    assert mse==0 and psnr is None and ssim==1


def test_metric_clamp():
    x=torch.ones(1,3,16,16)
    assert patch_scores(x*2,x)==(0.0,None,1.0)


def test_selection():
    assert score({'infinite_psnr_count':0,'mean_psnr':31}) > score({'infinite_psnr_count':0,'mean_psnr':30})


def test_freeze_and_fingerprint(monkeypatch):
    import phase2_checks.train_restormer_pilot as pilot
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.refinement=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,2))
            self.output=torch.nn.Linear(2,2)
    model=Model()
    monkeypatch.setattr(pilot,'EXPECTED',{'FT1':6,'FT2':12})
    params=configure(model,'FT2')
    assert sum(p.numel() for p in params)==12
    frozen=fingerprint(model,False)
    before=fingerprint(model,True)
    with torch.no_grad():
        params[0].add_(1)
    assert fingerprint(model,False)==frozen
    assert fingerprint(model,True)!=before
