"""E5: utility of federated averaging under the noise of the protocol (Table 11).

The verified protocol releases sum_i (x_i + xi_i), where x_i is the clipped and
encoded update and xi_i an exact discrete Gaussian share; this module trains a
model with exactly that aggregate, without running the cryptography, which
does not change the released value (Section 4.6).

Methods (columns of Table 11)
  nonprivate  FedAvg, no clipping, no noise
  clip        clipping and encoding only
  ldp         local DP: every client adds the full noise z * Delta_2 itself
  ddg         distributed discrete Gaussian, unverified (n shares of variance (z Delta_2)^2 / n)
  ours        the same shares, every one drawn with the protocol's exact sampler from its own seed
  drop_half   unverified, half of the clients skip their noise share

Noise.  'ours' always sums n exact discrete Gaussian shares (C sampler, parallel over
clients, overlapped with training).  The other noisy methods draw the aggregate noise
from a rounded Gaussian with the variance of the sum of their shares (--exact all makes
them exact too).  For sigma_c >> 1 the two have the same distribution up to a negligible
distance; --validate-noise measures it.

Engines
  batched  (default) all clients of a chunk train in parallel with torch.func.vmap; clipping,
           encoding, aggregation and server momentum stay on the device.
  loop     one client after another (the original implementation), for cross-checks.
  numpy    softmax regression on synthetic data, no PyTorch (smoke test).

Examples
  python -m vdpfl.fl_utility --dataset fmnist  --n 1000 --rounds 50 --seeds 3
  python -m vdpfl.fl_utility --dataset cifar10 --n 1000 --rounds 50 --seeds 3 --client-chunk 250
  python -m vdpfl.fl_utility --validate-noise --n 1000 --d 46826
  python -m vdpfl.fl_utility --dataset synthetic --n 100 --rounds 5 --seeds 1    # quick check, no download
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import threading
import time

import numpy as np

METHODS = ['nonprivate', 'clip', 'ldp', 'ddg', 'ours', 'drop_half']


def z_for_eps(eps, R, delta):
    """Noise multiplier giving (eps, delta)-DP after R rounds (RDP + Mironov, closed form)."""
    ld = math.log(1 / delta)
    a = (math.sqrt(ld + eps) - math.sqrt(ld)) ** 2      # a = R / (2 z^2)
    return math.sqrt(R / (2 * a))


def eps_for_z(z, R, delta):
    a = R / (2 * z * z)
    return a + 2 * math.sqrt(a * math.log(1 / delta))


# ---------------------------------------------------------------- noise of each method

def delta2(d, clip, S):
    nu_h = 1 + math.sqrt(d) / (2 * S * clip)
    return nu_h * S * clip


def shares(method, n, z, d, clip, S):
    """(number of noise shares, integer variance parameter of each share) in encoded units."""
    D = delta2(d, clip, S)
    if method == 'ldp':
        return n, int(math.ceil((z * D) ** 2))
    s2 = int(math.ceil((z * D) ** 2 / n))
    if method == 'drop_half':
        return n - n // 2, s2
    return n, s2


def exact_noise(count, s2, d, seed_bytes):
    """Sum of `count` exact discrete Gaussian shares, share i drawn from its own seed."""
    from . import group as gr
    keys = np.frombuffer(b''.join(hashlib.sha256(seed_bytes + i.to_bytes(4, 'little')).digest()
                                  for i in range(count)), dtype=np.uint8).reshape(count, 32)
    return gr.dgauss_sum(keys, s2, d)


def validate_noise(n, d, rounds, eps, R, delta, clip, S, seed=0):
    """Compare the exact sum of n shares with the rounded Gaussian of equal variance."""
    from scipy import stats
    z = z_for_eps(eps, R, delta)
    count, s2 = shares('ddg', n, z, d, clip, S)
    rng = np.random.default_rng(seed)
    ex = np.concatenate([exact_noise(count, s2, d, os.urandom(16)) for _ in range(rounds)]).astype(np.float64)
    ga = np.round(rng.standard_normal(ex.size) * math.sqrt(count * s2))
    sd = math.sqrt(count * s2)
    ks = stats.ks_2samp(ex / sd, ga / sd)
    out = dict(n=n, d=d, rounds=rounds, eps=eps, z=z, share_sigma=math.sqrt(s2), samples=int(ex.size),
               var_ratio_exact=float(ex.var() / (count * s2)), var_ratio_gauss=float(ga.var() / (count * s2)),
               ks_stat=float(ks.statistic), ks_p=float(ks.pvalue),
               kurtosis_exact=float(stats.kurtosis(ex)), kurtosis_gauss=float(stats.kurtosis(ga)))
    return out


# ---------------------------------------------------------------- numpy aggregation (loop / numpy engines)

def aggregate(updates, method, z, clip, S, rng, seed_bytes, exact_all=False):
    """Mean update released by `method` (float vector) from a list of client updates."""
    n = len(updates)
    d = updates[0].size
    if method == 'nonprivate':
        return np.mean(updates, axis=0)
    xs = []
    for u in updates:
        nrm = np.linalg.norm(u)
        u = u * min(1.0, clip / nrm) if nrm > 0 else u
        xs.append(np.round(S * u).astype(np.int64))
    total = np.sum(xs, axis=0).astype(np.float64)
    if method == 'clip':
        return total / (n * S)
    count, s2 = shares(method, n, z, d, clip, S)
    if method == 'ours' or exact_all:
        noise = exact_noise(count, s2, d, seed_bytes).astype(np.float64)
    else:
        noise = np.round(rng.standard_normal(d) * math.sqrt(count * s2))
    return (total + noise) / (n * S)


# ---------------------------------------------------------------- data

def dirichlet_partition(labels, n, alpha, rng):
    """Split indices into n clients with label proportions ~ Dir(alpha) and equal sizes."""
    classes = np.unique(labels)
    by_c = {c: list(rng.permutation(np.where(labels == c)[0])) for c in classes}
    size = len(labels) // n
    props = rng.dirichlet([alpha] * len(classes), size=n)
    parts = []
    for i in range(n):
        want = np.floor(props[i] * size).astype(int)
        want[np.argmax(props[i])] += size - want.sum()
        idx = []
        for c, w in zip(classes, want):
            take = min(w, len(by_c[c]))
            idx += [by_c[c].pop() for _ in range(take)]
        while len(idx) < size:                       # fill from the largest remaining class
            c = max(by_c, key=lambda q: len(by_c[q]))
            if not by_c[c]:
                break
            idx.append(by_c[c].pop())
        parts.append(np.array(idx, dtype=np.int64))
    return parts


def load_dataset(dataset, data_dir, seed):
    """Returns (X_train, y_train, X_test, y_test, channels, classes) as CPU tensors."""
    import torch
    if dataset == 'synthetic':
        g = torch.Generator().manual_seed(seed)
        mu = torch.randn(10, 1, 28, 28, generator=g)
        ytr = torch.randint(0, 10, (6000,), generator=g)
        yte = torch.randint(0, 10, (2000,), generator=g)
        Xtr = mu[ytr] + 2.0 * torch.randn(6000, 1, 28, 28, generator=g)
        Xte = mu[yte] + 2.0 * torch.randn(2000, 1, 28, 28, generator=g)
        return Xtr, ytr, Xte, yte, 1, 10
    import torchvision
    import torchvision.transforms as T
    if dataset in ('mnist', 'fmnist', 'emnist'):
        norm = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
        if dataset == 'emnist':
            tr = torchvision.datasets.EMNIST(data_dir, split='balanced', train=True, download=True, transform=norm)
            te = torchvision.datasets.EMNIST(data_dir, split='balanced', train=False, download=True, transform=norm)
            ncls = 47
        else:
            cls = dict(mnist=torchvision.datasets.MNIST, fmnist=torchvision.datasets.FashionMNIST)[dataset]
            tr = cls(data_dir, train=True, download=True, transform=norm)
            te = cls(data_dir, train=False, download=True, transform=norm)
            ncls = 10
        cin = 1
    elif dataset == 'cifar10':
        norm = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
        tr = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=norm)
        te = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=norm)
        cin, ncls = 3, 10
    else:
        raise ValueError(dataset)
    Xtr = torch.stack([tr[i][0] for i in range(len(tr))])
    ytr = torch.tensor([int(tr[i][1]) for i in range(len(tr))])
    Xte = torch.stack([te[i][0] for i in range(len(te))])
    yte = torch.tensor([int(te[i][1]) for i in range(len(te))])
    return Xtr, ytr, Xte, yte, cin, ncls


def make_cnn(cin, ncls):
    import torch.nn as nn
    if cin == 1:   # 46,826 parameters for 10 classes
        return nn.Sequential(nn.Conv2d(1, 16, 5), nn.GroupNorm(4, 16), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Conv2d(16, 32, 5), nn.GroupNorm(4, 32), nn.ReLU(), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, ncls))
    return nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(), nn.MaxPool2d(2),   # 122,890
                         nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, ncls))


def pick_device(device=None):
    import torch
    if device:
        return device
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


# ---------------------------------------------------------------- batched engine (default)

class BatchedTorch:
    """All clients of a chunk run local SGD in parallel (torch.func.vmap); everything stays on the device."""

    def __init__(self, dataset, n, seed, alpha=1.0, data_dir='data', device=None, lr=0.05, batch=16,
                 client_chunk=None):
        import torch
        self.torch = torch
        self.device = pick_device(device)
        torch.manual_seed(seed)
        Xtr, ytr, Xte, yte, cin, ncls = load_dataset(dataset, data_dir, seed)
        parts = dirichlet_partition(ytr.numpy(), n, alpha, np.random.default_rng(seed))
        size = min(len(p) for p in parts)
        idx = torch.as_tensor(np.stack([p[:size] for p in parts]))
        self.Xc = Xtr[idx].to(self.device)            # [n, size, C, H, W]
        self.yc = ytr[idx].to(self.device)            # [n, size]
        self.Xte, self.yte = Xte.to(self.device), yte.to(self.device)
        self.model = make_cnn(cin, ncls).to(self.device)
        self.names = [k for k, _ in self.model.named_parameters()]
        self.shapes = [p.shape for _, p in self.model.named_parameters()]
        self.sizes = [p.numel() for _, p in self.model.named_parameters()]
        self.d = sum(self.sizes)
        self.n, self.size, self.lr, self.batch = n, size, lr, batch
        self.chunk = client_chunk or n
        self.clients = range(n)

        from torch.func import functional_call, grad, vmap
        model = self.model

        def loss(params, x, y):
            return torch.nn.functional.cross_entropy(functional_call(model, params, (x,)), y)
        self._vgrad = vmap(grad(loss))
        self._fcall = functional_call

    def init(self):
        from torch.nn.utils import parameters_to_vector
        return parameters_to_vector(self.model.parameters()).detach().clone()

    def _unflatten(self, flat):
        """flat: [c, d] -> dict name -> [c, *shape]"""
        out, o = {}, 0
        for k, sh, sz in zip(self.names, self.shapes, self.sizes):
            out[k] = flat[:, o:o + sz].reshape(flat.shape[0], *sh)
            o += sz
        return out

    def _flatten(self, P, c):
        return self.torch.cat([P[k].reshape(c, -1) for k in self.names], dim=1)

    def local_updates(self, w, gen, epochs=1):
        """Updates of all clients, [n, d] float32 on the device."""
        torch = self.torch
        out = []
        for c0 in range(0, self.n, self.chunk):
            c1 = min(self.n, c0 + self.chunk)
            c = c1 - c0
            P = {k: v.contiguous() for k, v in self._unflatten(w.unsqueeze(0).expand(c, -1).clone()).items()}
            X, Y = self.Xc[c0:c1], self.yc[c0:c1]
            rows = torch.arange(c, device=self.device)[:, None]
            for _ in range(epochs):
                perm = torch.argsort(torch.rand(c, self.size, generator=gen, device=self.device), dim=1)
                for s in range(0, self.size, self.batch):
                    b = perm[:, s:s + self.batch]
                    g = self._vgrad(P, X[rows, b], Y[rows, b])
                    P = {k: P[k] - self.lr * g[k] for k in self.names}
            out.append(self._flatten(P, c) - w)
        return torch.cat(out, dim=0)

    def evaluate(self, w):
        torch = self.torch
        params = {k: v[0] for k, v in self._unflatten(w.unsqueeze(0)).items()}
        correct = 0
        with torch.no_grad():
            for s in range(0, len(self.yte), 2000):
                out = self._fcall(self.model, params, (self.Xte[s:s + 2000],))
                correct += (out.argmax(1) == self.yte[s:s + 2000]).sum().item()
        return correct / len(self.yte)


def train_batched(be, method, z, rounds, clip, seed, exact_all=False, server_lr=1.0, momentum=0.9,
                  local_epochs=1, S=None, log_every=10):
    torch = be.torch
    S = S or 2 ** 16 / clip
    dev = be.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    ngen = torch.Generator(device=dev).manual_seed(seed + 7919)
    w = be.init()
    vel = torch.zeros(be.d, dtype=torch.float64, device=dev)
    n = be.n
    seed_bytes = hashlib.sha256(b'vdpfl-e5' + seed.to_bytes(8, 'little') + method.encode()).digest()[:16]
    noisy = method not in ('nonprivate', 'clip')
    exact = noisy and (method == 'ours' or exact_all)
    curve = []
    for t in range(rounds):
        box = {}
        if exact:   # exact shares on CPU, overlapped with the training below
            count, s2 = shares(method, n, z, be.d, clip, S)
            th = threading.Thread(target=lambda: box.__setitem__(
                'noise', exact_noise(count, s2, be.d, seed_bytes + t.to_bytes(4, 'little'))))
            th.start()
        U = be.local_updates(w, gen, epochs=local_epochs)
        if method == 'nonprivate':
            mean = U.double().mean(0)
        else:
            nrm = U.norm(dim=1).clamp_min(1e-12)
            U = U * (clip / nrm).clamp(max=1.0)[:, None]
            total = torch.round(S * U).double().sum(0)
            if noisy:
                count, s2 = shares(method, n, z, be.d, clip, S)
                if exact:
                    th.join()
                    noise = torch.as_tensor(box['noise'], dtype=torch.float64, device=dev)
                else:
                    noise = torch.round(torch.randn(be.d, dtype=torch.float64, device=dev, generator=ngen)
                                        * math.sqrt(count * s2))
                total = total + noise
            mean = total / (n * S)
        vel = momentum * vel + mean
        w = (w.double() + server_lr * vel).float()
        if (t + 1) % log_every == 0 or t + 1 == rounds:
            curve.append((t + 1, be.evaluate(w)))
    return curve


# ---------------------------------------------------------------- loop engine and numpy backend

class LoopTorch:
    """The original one-client-at-a-time implementation (for cross-checks)."""

    def __init__(self, dataset, n, seed, alpha=1.0, data_dir='data', device=None, lr=0.05, batch=16):
        import torch
        self.torch = torch
        self.device = pick_device(device)
        torch.manual_seed(seed)
        Xtr, ytr, Xte, yte, cin, ncls = load_dataset(dataset, data_dir, seed)
        parts = dirichlet_partition(ytr.numpy(), n, alpha, np.random.default_rng(seed))
        self.clients = [(Xtr[p].to(self.device), ytr[p].to(self.device)) for p in parts]
        self.Xte, self.yte = Xte.to(self.device), yte.to(self.device)
        self.model = make_cnn(cin, ncls).to(self.device)
        self.lr, self.batch = lr, batch
        self.d = sum(p.numel() for p in self.model.parameters())

    def init(self):
        from torch.nn.utils import parameters_to_vector
        return parameters_to_vector(self.model.parameters()).detach().cpu().numpy().astype(np.float64)

    def _set(self, w):
        from torch.nn.utils import vector_to_parameters
        vector_to_parameters(self.torch.tensor(w, dtype=self.torch.float32, device=self.device),
                             self.model.parameters())

    def local_update(self, w, i, rng, epochs=1):
        torch = self.torch
        from torch.nn.utils import parameters_to_vector
        self._set(w)
        X, y = self.clients[i]
        opt = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        for _ in range(epochs):
            perm = torch.as_tensor(rng.permutation(len(y)), device=self.device)
            for s in range(0, len(y), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                torch.nn.functional.cross_entropy(self.model(X[b]), y[b]).backward()
                opt.step()
        return parameters_to_vector(self.model.parameters()).detach().cpu().numpy().astype(np.float64) - w

    def evaluate(self, w):
        torch = self.torch
        self._set(w)
        with torch.no_grad():
            return sum((self.model(self.Xte[s:s + 2000]).argmax(1) == self.yte[s:s + 2000]).sum().item()
                       for s in range(0, len(self.yte), 2000)) / len(self.yte)


class NumpyBackend:
    """Softmax regression on synthetic data; used for smoke tests without PyTorch."""

    def __init__(self, n, seed, d_in=20, classes=5, per_client=40):
        rng = np.random.default_rng(seed)
        mu = rng.standard_normal((classes, d_in)) * 1.5

        def sample(m):
            y = rng.integers(classes, size=m)
            return mu[y] + rng.standard_normal((m, d_in)), y
        self.clients = [sample(per_client) for _ in range(n)]
        self.test = sample(2000)
        self.shape = (d_in + 1, classes)
        self.d = self.shape[0] * self.shape[1]
        self.lr = 0.5

    def init(self):
        return np.zeros(self.d)

    def _logits(self, w, X):
        W = w.reshape(self.shape)
        return X @ W[:-1] + W[-1]

    def local_update(self, w, i, rng, epochs=1, batch=16):
        X, y = self.clients[i]
        w0 = w.copy()
        for _ in range(epochs):
            idx = rng.permutation(len(y))
            for s in range(0, len(y), batch):
                b = idx[s:s + batch]
                p = np.exp(self._logits(w, X[b]) - self._logits(w, X[b]).max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                p[np.arange(len(b)), y[b]] -= 1
                g = np.zeros(self.shape)
                g[:-1] = X[b].T @ p / len(b)
                g[-1] = p.mean(0)
                w = w - self.lr * g.ravel()
        return w - w0

    def evaluate(self, w):
        X, y = self.test
        return float((self._logits(w, X).argmax(1) == y).mean())


def train_loop(backend, method, z, rounds, clip, seed, exact_all=False, server_lr=1.0, momentum=0.9,
               local_epochs=1, S=None, log_every=10):
    rng = np.random.default_rng(seed)
    w = backend.init()
    S = S or 2 ** 16 / clip
    vel = np.zeros_like(w)
    n = len(backend.clients)
    seed_bytes = hashlib.sha256(b'vdpfl-e5' + seed.to_bytes(8, 'little') + method.encode()).digest()[:16]
    curve = []
    for t in range(rounds):
        ups = [backend.local_update(w, i, rng, epochs=local_epochs) for i in range(n)]
        mean = aggregate(ups, method, z, clip, S, rng, seed_bytes + t.to_bytes(4, 'little'), exact_all)
        vel = momentum * vel + mean
        w = w + server_lr * vel
        if (t + 1) % log_every == 0 or t + 1 == rounds:
            curve.append((t + 1, backend.evaluate(w)))
    return curve


# ---------------------------------------------------------------- driver

def runtime_info(engine, device=None):
    """Software and accelerator of the run (recorded in the output file; never raises)."""
    info = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__)
    if engine == 'numpy':
        return info
    try:
        import torch
        info.update(torch=torch.__version__, device=str(device))
        if str(device).startswith('cuda') and torch.cuda.is_available():
            dev = torch.device(device)
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            prop = torch.cuda.get_device_properties(idx)
            info.update(gpu=prop.name, gpu_memory_gib=round(prop.total_memory / 2 ** 30, 1),
                        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
            try:
                drv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader',
                                      '-i', str(idx)], capture_output=True, text=True, timeout=10)
                if drv.returncode == 0 and drv.stdout.strip():
                    info['nvidia_driver'] = drv.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
        elif str(device) == 'mps':
            info['gpu'] = 'Apple MPS'
    except Exception as e:      # the record must be written even if a query fails
        info['runtime_info_error'] = repr(e)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m vdpfl.fl_utility')
    ap.add_argument('--engine', choices=['batched', 'loop', 'numpy'], default='batched')
    ap.add_argument('--backend', choices=['torch', 'numpy'], default=None, help='deprecated: numpy = --engine numpy')
    ap.add_argument('--dataset', default='fmnist', help='fmnist, cifar10, mnist, emnist or synthetic')
    ap.add_argument('--n', type=int, default=1000, help='clients in the fixed cohort')
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--eps', type=float, nargs='+', default=[2.0, 4.0, 8.0])
    ap.add_argument('--delta', type=float, default=4e-6, help='delta_G of Theorem 6')
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--first-seed', type=int, default=0)
    ap.add_argument('--clip', type=float, default=0.5)
    ap.add_argument('--server-lr', type=float, default=1.0)
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--client-lr', type=float, default=0.05)
    ap.add_argument('--local-epochs', type=int, default=1)
    ap.add_argument('--alpha', type=float, default=1.0, help='Dirichlet label concentration')
    ap.add_argument('--client-chunk', type=int, default=None, help='clients trained at once (memory)')
    ap.add_argument('--exact', choices=['ours', 'all'], default='ours',
                    help="methods whose noise is drawn share by share with the exact sampler")
    ap.add_argument('--device', default=None)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--validate-noise', action='store_true', help='compare exact and Gaussian aggregate noise')
    ap.add_argument('--d', type=int, default=46826, help='dimension for --validate-noise')
    ap.add_argument('--out', default=os.path.join('results', 'rerun'))
    args = ap.parse_args(argv)
    if args.backend == 'numpy':
        args.engine = 'numpy'
    os.makedirs(args.out, exist_ok=True)
    clipS = 2 ** 16 / args.clip
    if args.validate_noise:
        rows = []
        for eps in args.eps:
            r = validate_noise(args.n, args.d, 5, eps, args.rounds, args.delta, args.clip, clipS)
            rows.append(r)
            print(json.dumps(r))
        with open(os.path.join(args.out, 'e5_noise_check.json'), 'w') as f:
            json.dump(rows, f, indent=1)
        return
    tag = args.dataset if args.engine != 'numpy' else 'numpy'
    fn = os.path.join(args.out, 'e5_%s.json' % tag)
    rows = []
    if os.path.exists(fn):   # resume: keep finished (seed, method, eps) runs with the same settings
        with open(fn) as f:
            old = json.load(f)
        same = {k: v for k, v in old['args'].items() if k not in ('seeds', 'first_seed', 'out', 'methods', 'eps')}
        cur = {k: v for k, v in vars(args).items() if k not in ('seeds', 'first_seed', 'out', 'methods', 'eps')}
        if same == cur:
            rows = old['rows']
            print('resuming: %d finished runs in %s' % (len(rows), fn))
    done = {(r['seed'], r['method'], r['eps']) for r in rows}
    t0 = time.time()
    runtime = None
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        if args.engine == 'numpy':
            be = NumpyBackend(args.n, seed)
        elif args.engine == 'loop':
            be = LoopTorch(args.dataset, args.n, seed, alpha=args.alpha, data_dir=args.data_dir,
                           device=args.device, lr=args.client_lr)
        else:
            be = BatchedTorch(args.dataset, args.n, seed, alpha=args.alpha, data_dir=args.data_dir,
                              device=args.device, lr=args.client_lr, client_chunk=args.client_chunk)
        if runtime is None:
            runtime = runtime_info(args.engine, getattr(be, 'device', None))
            print('runtime:', json.dumps(runtime), flush=True)
        for method in args.methods:
            for eps in ([None] if method in ('nonprivate', 'clip') else args.eps):
                if (seed, method, eps) in done:
                    continue
                z = z_for_eps(eps, args.rounds, args.delta) if eps else 0.0
                run_seed = seed * 1000 + METHODS.index(method) * 10 + int(eps or 0)
                kw = dict(exact_all=args.exact == 'all', server_lr=args.server_lr, momentum=args.momentum,
                          local_epochs=args.local_epochs)
                t1 = time.time()
                if args.engine == 'batched':
                    curve = train_batched(be, method, z, args.rounds, args.clip, run_seed, **kw)
                else:
                    curve = train_loop(be, method, z, args.rounds, args.clip, run_seed, **kw)
                rows.append(dict(seed=seed, method=method, eps=eps, z=z, acc=curve[-1][1], curve=curve, d=be.d,
                                 seconds=time.time() - t1, engine=args.engine,
                                 noise='exact' if method == 'ours' or (args.exact == 'all' and eps) else
                                 ('gaussian' if eps else 'none')))
                print(f"seed={seed} {method:10s} eps={eps} z={z:.3f} acc={curve[-1][1]:.4f} "
                      f"run {time.time() - t1:.0f}s, total {time.time() - t0:.0f}s", flush=True)
                with open(fn, 'w') as f:
                    json.dump(dict(args=vars(args), d=be.d, rows=rows, seconds=time.time() - t0, runtime=runtime),
                              f, indent=1)
    print('wrote', fn)


if __name__ == '__main__':
    main()
