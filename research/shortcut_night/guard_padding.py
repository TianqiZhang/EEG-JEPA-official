"""Inference-only boundary intervention. Channel and time padding change separately."""
import numpy as np
import torch
from torch.nn import functional as F

from guard_encode import data, weights, p, ROOT
from guard_mechanism import center
from summarize import SEEDS, save


def padded(conv, x, axis):
    assert conv.padding == (9, 3) and conv.kernel_size == (19, 7)
    assert axis in ('original', 'channel', 'time')
    x = F.pad(x, (3, 3, 0, 0), mode='circular' if axis == 'time' else 'constant')
    x = F.pad(x, (0, 0, 9, 9), mode='circular' if axis == 'channel' else 'constant')
    return F.conv2d(x, conv.weight, conv.bias, groups=conv.groups)


def template(net, x, axis):
    conv = net.patch_embedding.positional_encoding[0]
    def replace(module, inputs, result):
        return padded(module, inputs[0], axis)
    hook = conv.register_forward_hook(replace) if axis != 'original' else None
    try:
        total = 0.
        for batch in x.split(8):
            z = torch.stack(net(batch)).reshape(4, len(batch), 19, 30, 200)
            total = total + z.double().mean(3).sum(1)
        return center(total / len(x))
    finally:
        if hook is not None:
            hook.remove()


@torch.no_grad()
def run():
    x, fit = data('eyes')
    x = torch.from_numpy(x) / 100
    idx = np.random.default_rng(135).integers(19, size=len(x))
    copy = x[np.arange(len(x)), idx][:, None].expand_as(x).contiguous()
    train = fit.repeat(2)
    net = p.EEGJEPA().context_encoder.eval()
    rows = []
    for seed in SEEDS:
        for arm in ('Ahost', 'R', 'init'):
            net.load_state_dict(weights(seed, arm)[0])
            for signal, waveform in [('real', x[train]), ('copy', copy[train]), ('zero', x[:1]*0)]:
                for axis in ('original', 'channel', 'time'):
                    mu = template(net, waveform, axis)
                    if signal == 'real' and axis == 'original':
                        ref = mu
                    rms = mu.square().mean((1, 2)).sqrt()
                    proj = (mu*ref).mean((1, 2)) / ref.square().mean((1, 2))
                    if signal != 'real' and axis == 'channel':
                        assert rms.max() < 1e-4
                    for j, layer in enumerate((3, 6, 9, 12)):
                        rows.append(dict(seed=seed, arm=arm, signal=signal, circular_axis=axis,
                                         layer=layer, rms=float(rms[j]), projection=float(proj[j])))
            print(seed, arm, flush=True)
    save(ROOT/'tables', 'padding', rows)


if __name__ == '__main__':
    torch.set_num_threads(2)
    run()
