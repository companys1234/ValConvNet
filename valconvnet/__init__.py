import math
import torch
from torch import nn
import torch.nn.functional as F

class Lift(nn.Module):

    def __init__(self, soft=False):
        super().__init__()
        self.soft = soft
        if soft:
            self.t = nn.Parameter(torch.logit(torch.arange(1, 5) / 5))

    def forward(self, x):
        if not self.soft:
            m = (x[:, :, None] > x.new_tensor([0.2, 0.4, 0.6, 0.8])[None, None, :, None, None]).float().flatten(1, 2)
        if self.soft:
            m = ((x[:, :, None] - self.t.sigmoid()[None, None, :, None, None]) * 16).sigmoid().flatten(1, 2)
        m = F.pad(m, (2,) * 4)

        def s(z, h, w):
            return F.avg_pool2d(z, (h, w), 1, divisor_override=1)
        a = s(m, 5, 5)
        u = m[..., 1:] * m[..., :-1]
        e = s(u, 5, 4) + s(m[:, :, 1:] * m[:, :, :-1], 4, 5)
        f = s(u[:, :, 1:] * u[:, :, :-1], 4, 4)
        return torch.cat([a / 25, (4 * a - 2 * e) / (5 * math.sqrt(2 * math.pi)), a - e + f], 1)

class ValConv2d(nn.Module):

    def __init__(self, i, o, k=3, stride=1, kind='conv', table_seed=17):
        if kind not in ('conv', 'product', 'dual', 'random', 'tri', 'shuffle') or k < 1 or k % 2 == 0:
            raise ValueError('Invalid operator or kernel size')
        super().__init__()
        self.kind = kind
        self.s = stride
        self.p = k // 2
        n = {'tri': 6, 'dual': 5}.get(kind, 3)
        self.w = nn.Parameter(torch.randn(n, o, i, k, k) / math.sqrt(i * k * k))
        r = torch.randn(3, 3, 3, device='cpu', generator=torch.Generator().manual_seed(table_seed))
        self.register_buffer('r', (r / r.square().sum((1, 2), keepdim=True).sqrt()).to(self.w))

    def kernel(self):
        a, b, c, *d = self.w.unbind()
        z = torch.zeros_like(a)
        k = self.kind
        h = math.pi / 2
        rows = [[a, z, z], [b, a, z], [c, h * b, a]]
        if k == 'product':
            rows = [[c, h * b, a], [z, c, b], [z, z, c]]
        if k == 'tri':
            rows = [[a, z, z], [b, c, z], d]
        if k == 'shuffle':
            rows = [[b, z, z], [a, c, z], [a, h * b, a]]
        if k == 'dual':
            rows = [[a, d[0], d[1]], [b, a, d[0]], [c, b, a]]
        if k == 'random':
            t = torch.einsum('ijk,kopxy->iojpxy', self.r, self.w)
            return t.flatten(0, 1).flatten(1, 2)
        return torch.cat([torch.cat(row, 1) for row in rows])

    def forward(self, x):
        return F.conv2d(x, self.kernel(), stride=self.s, padding=self.p)

class Act(nn.Module):

    def forward(self, x):
        a, b, c = x.chunk(3, 1)
        s = a.sigmoid()
        d = s * (1 - s)
        g = s + a * d
        return torch.cat([a * s, g * b, g * c + 0.5 * (2 * d + a * d * (1 - 2 * s)) * b.square()], 1)

class Block(nn.Module):

    def __init__(self, i, o, s, kind, table_seed):
        super().__init__()

        def conv(i, o, k, s, second=False):
            op = ('product' if second else 'conv') if kind == 'alt' else 'conv' if kind in ('jet', 'hard', 'soft', 'zero') else kind
            return nn.Conv2d(3 * i, 3 * o, k, s, k // 2, bias=False) if kind.startswith('dense') else ValConv2d(i, o, k, s, op, table_seed)
        act = Act if kind == 'jet' else nn.SiLU
        self.f = nn.Sequential(conv(i, o, 3, s), nn.BatchNorm2d(3 * o), act(), conv(o, o, 3, 1, True), nn.BatchNorm2d(3 * o))
        self.skip = nn.Identity() if i == o and s == 1 else nn.Sequential(conv(i, o, 1, s), nn.BatchNorm2d(3 * o))
        self.act = act()

    def forward(self, x):
        return self.act(self.f(x) + self.skip(x))

class Hybrid(nn.Module):

    def __init__(self, soft):
        super().__init__()
        self.lift = Lift(soft is True)
        self.zero = soft is None

    def forward(self, x):
        return torch.cat([torch.cat([u, v], 1) for u, v in zip(x.chunk(3, 1), (x.new_zeros(len(x), 36, *x.shape[2:]) if self.zero else self.lift(x)).chunk(3, 1))], 1)

def create_model(kind='alt', num_classes=10, width=12, table_seed=17):
    if kind not in 'conv product alt dual random shuffle tri jet hard soft zero dense dense_matched dense_dual'.split():
        raise ValueError('Unknown model')
    if width < 1 or num_classes < 1:
        raise ValueError('Expected positive width and num_classes')
    w = width
    C = num_classes
    if kind in ('dense_matched', 'dense_dual'):
        with torch.device('meta'):
            target = params(create_model('dual' if kind == 'dense_dual' else 'conv', C, w))
            w = min(range(1, w + 1), key=lambda j: abs(params(create_model('dense', C, j)) - target))
    hybrid = kind in ('soft', 'hard', 'zero')
    i = 13 if hybrid else 1
    layers = [Hybrid(None) if kind == 'zero' else Hybrid(kind == 'soft') if hybrid else nn.Identity()]
    for j in range(3):
        o = w * 2 ** j
        layers.append(Block(i, o, 1 if j == 0 else 2, kind, table_seed))
        i = o
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3 * i, C))

def params(m):
    return sum((p.numel() for p in m.parameters()))
