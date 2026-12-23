"""Flow matching on the straight path between data and noise: training loss, classifier-free guidance, samplers.

Convention: t = 0 is data and t = 1 is noise,
    x_t = (1 - t) x_0 + t eps,        the network predicts the velocity v = eps - x_0.
From a velocity at (x, t):  eps_hat = x + (1 - t) v  and the score is -eps_hat / t.
This is the "linear path, velocity prediction" setting of SiT (Ma et al., 2024) with the time axis running the same way.

Samplers go from t = 1 to t = 0:
    sample_ode   Euler (1 network call per step) or Heun (2 calls per step) on  x' = v
    sample_sde   Euler-Maruyama on the reverse-time SDE with diffusion coefficient w(t) = t, on `steps` points from
                 t = 1 to t = 0.04, then one noise-free step to t = 0 (1 call per step). The paper uses 250 steps.
"""
import torch


def flow_matching_loss(model, x0, y, num_classes=1000, label_drop=0.1, t=None, noise=None, exit_pass=None):
    """Returns (mean loss, per-sample loss, exit loss).

    t ~ U[0, 1] and eps ~ N(0, I) are drawn from the global generator of x0's device unless given; labels are then
    replaced by the "no class" label with probability label_drop. With exit_pass=k the model also returns the
    prediction decoded after pass k, and the third value is its mean flow-matching loss (otherwise None)."""
    B = x0.shape[0]
    if t is None:
        t = torch.rand(B, device=x0.device)
    if noise is None:
        noise = torch.randn_like(x0)
    tb = t.view(B, 1, 1, 1)
    xt = (1 - tb) * x0 + tb * noise
    if label_drop > 0:
        drop = torch.rand(B, device=x0.device) < label_drop
        y = torch.where(drop, torch.full_like(y, num_classes), y)
    target = (noise - x0).float()
    out, out_exit = (model(xt, t, y), None) if exit_pass is None else model(xt, t, y, exit_pass=exit_pass)
    per_sample = (out.float() - target).pow(2).mean(dim=(1, 2, 3))
    exit_loss = None if out_exit is None else (out_exit.float() - target).pow(2).mean(dim=(1, 2, 3)).mean()
    return per_sample.mean(), per_sample, exit_loss


def make_velocity_fn(model, y, cfg_scale=1.0, null_class=1000):
    """v(x, t) for the samplers, with a float t. cfg_scale w != 1 applies classifier-free guidance,
    v = v_uncond + w (v_cond - v_uncond), with both halves in one network call of twice the batch size."""
    y_null = torch.full_like(y, null_class)

    def v(x, t):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        if cfg_scale == 1.0:
            return model(x, tt, y).float()
        out = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, y_null])).float()
        v_cond, v_uncond = out.chunk(2)
        return v_uncond + cfg_scale * (v_cond - v_uncond)

    return v


@torch.no_grad()
def sample_ode(v, noise, steps=50, method="euler"):
    """Integrate from `noise` at t = 1 to t = 0 in equal steps."""
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()
    x = noise.float()
    for t, t_next in zip(ts[:-1], ts[1:]):
        h = t_next - t
        d = v(x, t)
        if method == "euler":
            x = x + h * d
        elif method == "heun":
            x = x + h * 0.5 * (d + v(x + h * d, t_next))
        else:
            raise ValueError(method)
    return x


@torch.no_grad()
def sample_sde(v, noise, steps=250, last_step=0.04, generator=None, draw=None, on_step=None):
    """Stochastic sampler; the noise of the steps comes from `generator`, or from the function draw() if given.
    on_step(i, t, x, velocity) is called at every network call, before x is updated (for recordings)."""
    ts = torch.linspace(1.0, last_step, steps).tolist()
    x = noise.float()

    def drift(vel, x, t):
        score = -(x + (1 - t) * vel) / t
        return vel - 0.5 * t * score  # w(t) = t

    for i, t in enumerate(ts):
        last = i == steps - 1
        if not last:
            step_noise = torch.randn(x.shape, device=x.device, generator=generator) if draw is None else draw()
        vel = v(x, t)
        if on_step is not None:
            on_step(i, t, x, vel)
        if last:
            return x - t * drift(vel, x, t)
        h = t - ts[i + 1]
        x = x - h * drift(vel, x, t) + (t * h) ** 0.5 * step_noise
