import torch
from torch import nn
import torch.nn.functional as F
FULL = dict(W=[48, 96, 160, 288, 512], enc=[1, 1, 1, 3, 4], dec=[1, 1, 1, 1], ms=1)
MW = (16, 32, 64, 128)
DEFAULT = [75.0, 70.0, 0.0, 31.0, 13.0, 27.0]
A = lambda x: F.leaky_relu(x, 0.1)

class Stage(nn.Module):

    def __init__(s, a, c, n):
        super().__init__()
        s.inp = nn.Conv2d(a, c, 3, padding=1)
        s.blocks = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(n)])

    def forward(s, x, film=None):
        x = s.inp(x)
        if film is not None:
            g, b = film.chunk(2, 1)
            x = x * (1 + g) + b
        x = A(x)
        for c in s.blocks:
            x = A(c(x))
        return x

class Pyr(nn.Module):

    def __init__(s, W, i, o, enc, dec):
        super().__init__()
        s.enc = nn.ModuleList()
        s.proj = nn.ModuleList()
        s.dec = nn.ModuleList()
        c = i
        for w, n in zip(W, enc):
            s.enc.append(Stage(c, w, n))
            c = w
        for w, n in zip(W[-2::-1], dec):
            s.proj.append(nn.Conv2d(c, w, 1))
            s.dec.append(Stage(w, w, n))
            c = w
        s.head = nn.Conv2d(c, o, 3, padding=1)

    def forward(s, x, f=None):
        K = []
        L = len(s.enc)
        for i, l in enumerate(s.enc):
            if i:
                x = F.avg_pool2d(x, 2)
            x = l(x, f and f[i])
            K.append(x)
        for j, (p, l) in enumerate(zip(s.proj, s.dec)):
            x = l(F.interpolate(p(x), scale_factor=2.0, mode='nearest') + K[-2 - j], f and f[L + j])
        return s.head(x)

def film(n):
    return nn.Sequential(nn.Linear(21, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, n))

def pairs(v):
    v = v.float() / 100
    i, j = torch.triu_indices(6, 6, offset=1, device=v.device)
    return torch.cat((v, v[:, i] * v[:, j]), 1)
up = lambda x: F.interpolate(x.float(), scale_factor=2.0, mode='bicubic', align_corners=False).clamp(0, 1)

class Slim(nn.Module):

    def __init__(s, cfg=FULL):
        super().__init__()
        s.cfg = cfg
        W = list(cfg['W'])
        s.dims = W + W[-2::-1]
        s.motion = Pyr(MW, 6, 3, (1, 1, 1, 4), (1, 1, 1))
        s.restore = Pyr(W, 16, 12, cfg['enc'], cfg['dec'])
        s.film = film(sum(s.dims) * 2)

    def condition(s, v):
        return list(s.film(pairs(v).to(s.film[0].weight.dtype))[:, :, None, None].split([d * 2 for d in s.dims], 1))

    def past(s, x, prev, hist):
        b, _, h, w = x.shape
        z = torch.cat((x, prev), 1).float()
        ms = s.cfg['ms']
        if ms > 1:
            z = F.avg_pool2d(z, ms)
        fl = s.motion(z.to(s.film[0].weight.dtype)).float()
        if ms > 1:
            fl = F.interpolate(fl, scale_factor=float(ms), mode='bilinear', align_corners=False) * torch.tensor([ms * 1.0, ms * 1.0, 1.0], device=x.device).view(1, 3, 1, 1)
        dx, dy, cf = fl.split(1, 1)
        ys = (torch.arange(2 * h, device=x.device, dtype=torch.float32) + 0.5) / h - 1
        xs = (torch.arange(2 * w, device=x.device, dtype=torch.float32) + 0.5) / w - 1
        uv = F.interpolate(torch.cat((dx * (2 / w), dy * (2 / h)), 1), scale_factor=2.0, mode='bilinear', align_corners=False)
        al = F.grid_sample(hist.float(), torch.stack((xs[None, None, :] + uv[:, 0], ys[None, :, None] + uv[:, 1]), -1), align_corners=False, padding_mode='border')
        return torch.cat((F.pixel_unshuffle(al, 2), cf.sigmoid()), 1)

    def finish(s, x, past, v):
        return (up(x) + F.pixel_shuffle(s.restore(torch.cat((x.float(), past), 1).to(s.film[0].weight.dtype), s.condition(v)).float(), 2)).clamp(0, 1)

    def forward(s, x, v, prev=None, hist=None):
        if prev is None:
            prev, hist = (x, up(x))
        return s.finish(x, s.past(x, prev, hist), v)

class Rep(nn.Conv2d):
    edge = 'replicate'

    def forward(s, x):
        p = s.padding[0]
        if p and Rep.edge == 'replicate':
            x, p = (F.pad(x, [p] * 4, mode='replicate'), 0)
        return F.conv2d(x, s.weight, s.bias, s.stride, p, 1, s.groups)

class Res(nn.Module):

    def __init__(s, c, k):
        super().__init__()
        s.a, s.b = (Rep(c, k, 3, padding=1), Rep(k, c, 3, padding=1))

    def forward(s, x):
        return x + s.b(F.silu(s.a(x)))

class Norm(nn.Module):

    def __init__(s, c):
        super().__init__()
        s.w = nn.Parameter(torch.ones(1, 1, c))

    def forward(s, x):
        return x * s.w / (x.square().mean(-1, keepdim=True) + 1e-05).sqrt()

class Think(nn.Module):

    def __init__(s, c, h, ff):
        super().__init__()
        s.h = h
        s.pos = Rep(c, c, 3, padding=1, groups=c)
        s.n2 = Norm(c)
        s.f = nn.Conv2d(c, ff, 1)
        s.d = Rep(ff, ff, 3, padding=1, groups=ff)
        s.g = nn.Conv2d(ff, c, 1)
        if h:
            s.n1 = Norm(c)
            s.q = nn.Linear(c, h * 192, bias=False)
            s.o = nn.Linear(h * 64, c)

    def sp(s, t):
        b, n, c = t.shape
        return t.view(b, n, s.h, 64).transpose(1, 2)

    def forward(s, x):
        b, c, h, w = x.shape
        x = x + s.pos(x)
        t = x.flatten(2).transpose(1, 2)
        if s.h:
            q, k, v = [s.sp(z) for z in s.q(s.n1(t)).chunk(3, -1)]
            t = t + s.o(F.scaled_dot_product_attention(F.normalize(q, dim=-1) * 11.2, F.normalize(k, dim=-1) * 1.4, v).transpose(1, 2).flatten(2))
        z = s.f(s.n2(t).transpose(1, 2).reshape(b, c, h, w))
        return t.transpose(1, 2).reshape(b, c, h, w) + s.g(F.silu(z + s.d(z)))

class Steer(nn.Module):

    def __init__(s, c, e, h):
        super().__init__()
        s.k = c // 2
        s.a = Rep(e, h, 3, padding=1)
        s.b = Rep(h, c, 3, padding=1)

    def forward(s, x, e):
        m, t = s.b(F.silu(s.a(e))).chunk(2, 1)
        return torch.cat((x[:, :s.k] * (1 + m) + t, x[:, s.k:]), 1)

def grains(H, W, device='cuda'):
    return [torch.randn(1, 1, H * k // 8, W * k // 8, device=device, generator=torch.Generator(device).manual_seed(7 + j))[0, 0] for j, k in enumerate((1, 2, 4, 8, 16))]

class FaceSR(nn.Module):

    def __init__(s, c):
        super().__init__()
        E, D, W = (c['E'], c['D'], c['W'])
        assert c['F'] == 32 and [2 * k for k in c['lk']] == D and (not any((b[2] for b in c['B'])))
        s.i = Rep(3, E[0], 3, padding=1)
        s.e = nn.ModuleList((nn.Sequential(*[Res(a, k) for k in K]) for a, K in zip(E, c['ek'])))
        s.dn = nn.ModuleList((Rep(a, b, 4, 2, 1) for a, b in zip(E, E[1:] + [W])))
        s.brain = nn.ModuleList((Think(W, b[0], b[1]) for b in c['B']))
        s.up = nn.ModuleList([Rep(W, D[0], 3, padding=1), Rep(D[0], D[1], 3, padding=1), Rep(D[1], D[2], 3, padding=1), nn.Conv2d(D[2], D[3] * 4, 1)])
        s.look = nn.ModuleList((Steer(a, b, h) for a, b, h in zip(D, E[::-1], c['lh'])))
        s.d = nn.ModuleList((nn.Sequential(*[Res(a, k) for k in K]) for a, K in zip(D, c['dk'])))
        s.f1, s.f2, s.f3 = (Rep(32, 128, 3, padding=1), Rep(32, 32, 3, padding=1), Rep(32, 3, 3, padding=1))
        s.D = D
        s.g = nn.ParameterList((nn.Parameter(torch.zeros(1, w, 1, 1)) for w in D + [32]))

    def strength(s, j):
        return s.g[j]

    def forward(s, x, v=None, prev=None, hist=None):
        G = grains(*x.shape[2:], x.device)
        z = s.i(x * 2 - 1)
        K = []
        g = lambda j, z: z + s.g[j] * G[j].to(z.dtype)
        for e, d in zip(s.e, s.dn):
            z = e(z)
            K.append(z)
            z = d(z)
        for b in s.brain:
            z = b(z)
        for j in range(4):
            z = s.up[j](F.interpolate(z, scale_factor=2.0, mode='bilinear', align_corners=False)) if j < 3 else F.pixel_shuffle(s.up[j](z), 2)
            z = s.d[j](s.look[j](g(j, z), K[3 - j]))
        z = g(4, F.pixel_shuffle(s.f1(F.silu(z)), 2))
        return s.f3(z + F.silu(s.f2(z))).clamp(0, 1)

def make(cfg, weights):
    with torch.device('meta'):
        n = FaceSR(cfg) if cfg['net'] == 'facesr' else Slim(cfg)
    n.load_state_dict({k: v.float() for k, v in weights.items()}, assign=True)
    return n.eval().requires_grad_(False)
