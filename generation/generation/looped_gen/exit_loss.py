"""The exit loss: makes a looped model usable with fewer passes than it was trained with.

At every training step one earlier pass k is drawn uniformly from 1 .. loops - 1. The network runs once at full depth;
the feature map of the looped stage after pass k is decoded a second time with the same decoder and final layer
(HourglassDenoiser.forward(..., exit_pass=k)), and that prediction gets its own flow-matching loss on the same
(x_t, t, class):

    total loss = loss(all passes) + exit_weight * loss(exit after pass k)          (exit_weight 0.5 in the paper)

No parameter is added, so a checkpoint of the plain model can be fine-tuned directly. At sampling time, running the
model with loops=k computes exactly the prediction that was trained at exit k.
"""
import torch


class ExitPasses:
    """The random pass k of every training step, as a function of the step alone.

    The draws come from a CPU generator of their own. Data order, noise, timesteps and label dropping are therefore the
    same as in a run without the exit loss, all GPUs use the same k, and a resumed run continues the same sequence."""

    SEED = 0x1352959  # fixed seed of the paper's exit-loss runs; another value gives another sequence of passes

    def __init__(self, loops, seed=SEED):
        self.loops, self.seed = loops, seed
        self.generator, self.position = None, None

    def __call__(self, step):
        if self.position != step:  # first call, or a jump: replay the first `step` draws
            self.generator = torch.Generator().manual_seed(self.seed)
            if step:
                torch.randint(1, self.loops, (step,), generator=self.generator)
        self.position = step + 1
        return int(torch.randint(1, self.loops, (1,), generator=self.generator))


class ExitLossMeter:
    """Running mean (decay 0.99 over the steps at which that pass was drawn) of the exit loss of every pass, for the log."""

    def __init__(self, loops, decay=0.99):
        self.decay, self.mean = decay, [None] * (loops - 1)

    def update(self, k, loss):
        loss, old = loss.detach().float(), self.mean[k - 1]
        self.mean[k - 1] = loss if old is None else self.decay * old + (1 - self.decay) * loss

    def values(self):
        return [None if m is None else round(float(m), 4) for m in self.mean]
