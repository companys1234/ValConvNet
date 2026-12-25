import pytest
import torch
from valconvnet import create_model, ValConv2d

torch.set_num_threads(2)

@pytest.mark.parametrize('kind', 'conv product alt dual random shuffle tri jet hard soft zero dense dense_matched dense_dual'.split())
def test_model(kind):
    m = create_model(kind, num_classes=4, width=3)
    y = m(torch.rand(2, 3, 16, 16))
    assert y.shape == (2, 4)
    y.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())

def test_reversal():
    a = ValConv2d(1, 1)
    b = ValConv2d(1, 1, kind='product')
    with torch.no_grad():
        b.w.copy_(a.w.flip(0))
    x = torch.randn(2, 3, 8, 8)
    torch.testing.assert_close(b(x), a(x.flip(1)).flip(1))

def test_tables():
    def table(seed):
        return ValConv2d(1, 1, kind='random', table_seed=seed).r
    assert torch.equal(table(17), table(17))
    assert not torch.equal(table(17), table(31))
