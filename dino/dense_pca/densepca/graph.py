"""The spectral-graph alternative of the supplement: eigenvectors of a neighbour graph in place of the two PCAs.

1. Subtract the mean over all cells of the fitted images; scale every cell to length 1.
2. Nodes: the same for maps averaged to about 3.5 x 3.5 cells, all fitted images together. Every node is linked to 20
   neighbours, spread evenly over the fitted images. Weight: cosine similarity, negative values set to 0; the matrix is
   averaged with its transpose, and a small constant links everything.
3. Mask: the first non-constant solution of (D - W) x = lambda D x (D: diagonal matrix of the row sums of W), cut at its
   mean. The object is the side that touches the image border less.
4. Colours: a second graph over the nodes inside the mask; solutions 1 to 3 as red, green and blue.
Cells that are no nodes, and held-out images, get the weighted mean of x over their 20 nearest nodes, divided by
1 - lambda (Nystroem extension)."""
import torch
import torch.nn.functional as F

from .pca import object_side, stretch, to_bytes

NEIGHBOURS, FLOOR, CELLS_PER_NODE = 20, 1e-5, 3.5


def to_nodes(m):
    """(n, C, h, w) -> (n, C, h / 3.5, w / 3.5), antialiased. Cells sit at (i / h, j / w), so neighbouring pairs are averaged
    first; that moves the samples to the usual centres (i + .5) / h."""
    size = [int(n / CELLS_PER_NODE) for n in m.shape[-2:]]
    m = F.avg_pool2d(F.pad(m.float(), (0, 1, 0, 1), mode="replicate"), 2, stride=1)
    return F.interpolate(m, size=size, mode="bilinear", antialias=True, align_corners=False)


def largest_eigenpairs(apply, constant, k, steps=300, tol=1e-7):
    """Lanczos iteration with full reorthogonalisation. The k largest eigenpairs of a symmetric matrix, given as the function
    v -> A v, among the vectors orthogonal to `constant` (unit length). -> values (k,), vectors (n, k), largest first"""
    def free(v):
        return v - constant * (constant @ v)
    n = len(constant)
    q = free(torch.randn(n, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(constant.device))
    Q, a, b = torch.zeros(n, steps, dtype=torch.float64, device=q.device), [], []
    Q[:, 0] = q / q.norm()
    for j in range(steps):
        v = free(apply(Q[:, j]))
        a.append(float(v @ Q[:, j]))
        for _ in range(2):
            v = free(v - Q[:, :j + 1] @ (Q[:, :j + 1].T @ v))
        b.append(float(v.norm()))
        last = j == steps - 1 or b[-1] < 1e-12
        if last or (j >= 2 * k and j % 10 == 0):
            off = torch.tensor(b[:-1], dtype=torch.float64)
            values, S = torch.linalg.eigh(torch.diag(torch.tensor(a, dtype=torch.float64)) + torch.diag(off, 1) + torch.diag(off, -1))
            if last or b[-1] * float(S[-1, -k:].abs().max()) < tol:
                break
        Q[:, j + 1] = v / b[-1]
    return values[-k:].flip(0).to(q.device), Q[:, :len(a)] @ S[:, -k:].flip(1).to(q.device)


class Graph:
    """nodes (n, C) of unit length; image (n,): which fitted image each node comes from. x: the first k non-constant
    solutions (n, k), the entry with the largest absolute value positive; value: their lambda"""

    def __init__(self, nodes, image, k):
        self.nodes, self.members = nodes, [torch.nonzero(image == g)[:, 0] for g in image.unique()]
        j, w = self.nearest(nodes, True)
        W = torch.zeros(len(nodes), len(nodes), dtype=torch.float64, device=nodes.device).scatter_(1, j, w)
        W = (W + W.T) / 2 + FLOOR
        d = W.sum(1)
        r = d.rsqrt()
        value, u = largest_eigenpairs(lambda v: r * (W @ (r * v)), d.sqrt() / d.sum().sqrt(), k)
        x = r[:, None] * u
        self.value, self.x = 1 - value, x * torch.sign(x.gather(0, x.abs().argmax(0, keepdim=True)))

    def nearest(self, cells, are_nodes=False, chunk=8192):
        """neighbours of each cell among the nodes, spread evenly over the images -> index, weight"""
        per, extra = divmod(min(NEIGHBOURS, len(self.nodes) - 1), len(self.members))
        J, W = [], []
        for a in range(0, len(cells), chunk):
            s = cells[a:a + chunk] @ self.nodes.T
            if are_nodes:                                                  # a node is not its own neighbour
                r = torch.arange(len(s), device=s.device)
                s[r, r + a] = -9
            j, w = [], []
            for n, m in enumerate(self.members):
                v, i = s[:, m].topk(min(max(1, per + (n < extra)), len(m) - 1), 1)
                j.append(m[i]), w.append(v.clamp_min(0))
            J.append(torch.cat(j, 1)), W.append(torch.cat(w, 1))
        return torch.cat(J), torch.cat(W).double()

    def extend(self, cells):
        """the solutions at any other cells (m, C) -> (m, k)"""
        j, w = self.nearest(cells)
        x = (w[..., None] * self.x[j]).sum(1) + FLOOR * self.x.sum(0)
        return x / (w.sum(1) + FLOOR * len(self.nodes))[:, None] / (1 - self.value)


def pictures(maps, fit):
    """-> bool masks (n, h, w), uint8 pictures (n, h, w, 3) that are black outside the mask, info (as densepca.pca.pictures)"""
    if not 1 <= fit <= len(maps):
        raise ValueError(f"cannot fit on {fit} of {len(maps)} images")
    maps = torch.stack([m.float() for m in maps])
    n, _, h, w = maps.shape
    mean = maps[:fit].transpose(0, 1).flatten(1).mean(1)

    def unit(m):                                                           # (n, C, h, w) -> (n, cells, C)
        return F.normalize(m.flatten(2).transpose(1, 2) - mean, dim=2)
    coarse = to_nodes(maps[:fit])
    cells, nodes, shape = unit(maps), unit(coarse), coarse.shape[2:]
    image = torch.arange(fit, device=maps.device)[:, None].expand(nodes.shape[:2])

    g = Graph(nodes.flatten(0, 1), image.flatten(), 1)
    cut = g.x[:, 0].mean()
    side, a, b = object_side((g.x[:, 0] > cut).reshape(fit, *shape))
    mask = torch.stack([side * (g.extend(c)[:, 0] - cut) > 0 for c in cells]).reshape(n, h, w)
    info = dict(mask=dict(eigenvalue=float(g.value[0]), object_cells_on_border=a, background_cells_on_border=b),
                object_share=mask.float().mean((1, 2)).tolist())

    inside = to_nodes(mask[:fit, None])[:, 0].flatten(1) > .5
    if int(inside.sum()) < 50:
        return mask.cpu().numpy(), torch.zeros(n, h, w, 3, dtype=torch.uint8).numpy(), dict(info, colour=None)
    g = Graph(nodes[inside], image[inside], 3)
    colour = torch.stack([g.extend(c).T.reshape(3, h, w).float() for c in cells])
    info["colour"] = dict(eigenvalues=g.value.tolist())
    return mask.cpu().numpy(), to_bytes(stretch(colour, mask, fit), mask).cpu().numpy(), info
