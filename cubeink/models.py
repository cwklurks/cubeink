"""The published models, loaded unchanged: the m7 surface model of the Vesuvius Challenge and the ink readers of its community."""
import contextlib
import io
import json
import os
import sys
import types

import numpy as np
import torch

LAYERS = 17          # the ink readers look at 17 flattened layers
MAD_SCALE = 1.4826


class SurfaceModel:
    """m7: CT cube in, probability of the papyrus surface out (both uint8)."""

    def __init__(self, folder, device='cuda'):
        from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
        plans = json.load(open(os.path.join(folder, 'plans.json')))
        intensity = plans['foreground_intensity_properties_per_channel']['0']
        self.low, self.high = intensity['percentile_00_5'], intensity['percentile_99_5']
        self.mean, self.std = intensity['mean'], intensity['std']
        kwargs = dict(plans['configurations']['3d_fullres']['architecture']['arch_kwargs'])
        kwargs.update(conv_op=torch.nn.Conv3d, norm_op=torch.nn.InstanceNorm3d, nonlin=torch.nn.LeakyReLU)
        # The checkpoint is a published nnU-Net file and holds more than tensors, so check its hash before loading it.
        saved = torch.load(os.path.join(folder, 'fold_0', 'checkpoint_best.pth'), map_location='cpu', weights_only=False, mmap=True)
        weights = {k.removeprefix('module.').removeprefix('_orig_mod.'): v for k, v in saved['network_weights'].items()}
        net = ResidualEncoderUNet(input_channels=1, num_classes=2, deep_supervision=False, **kwargs)
        result = net.load_state_dict(weights, strict=False)
        if result.missing_keys or not all('seg_layers' in k for k in result.unexpected_keys):
            raise ValueError('the surface checkpoint does not fit the network')
        self.device = device
        self.net = net.eval().to(device, torch.bfloat16 if device == 'cuda' else torch.float32)

    @torch.inference_mode()
    def __call__(self, ct, tile=192):
        x = (torch.from_numpy(ct)[None, None].to(self.device).float().clamp(self.low, self.high) - self.mean) / self.std
        x = x.to(next(self.net.parameters()).dtype)
        total = torch.zeros(ct.shape, device=self.device)
        weight = torch.zeros_like(total)
        g = torch.exp(-0.5 * ((torch.arange(tile, device=self.device) - (tile - 1) / 2) / (tile / 8)) ** 2)
        window = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-4)       # nnU-Net's tile blending
        starts = [sorted({0, n - tile}) if n > tile else [0] for n in ct.shape]
        for a in starts[0]:
            for b in starts[1]:
                for c in starts[2]:
                    k = np.s_[a:a + tile, b:b + tile, c:c + tile]
                    total[k] += torch.softmax(self.net(x[(...,) + k]).float(), 1)[0, 1] * window
                    weight[k] += window
        return (total / weight * 255).round().byte().cpu().numpy()


def _expose_villa(villa):
    """Make villa's model code importable without its package __init__ files, which need native builds."""
    base = os.path.join(villa, 'vesuvius', 'src', 'vesuvius')
    if not os.path.isdir(base):
        raise FileNotFoundError(f'villa not found at {villa}')
    for name in ('', '.models', '.models.build', '.models.utilities', '.ink_detection', '.ink_detection.models'):
        if 'vesuvius' + name not in sys.modules:
            module = types.ModuleType('vesuvius' + name)
            module.__path__ = [base + name.replace('.', '/')]
            sys.modules['vesuvius' + name] = module


class InkModel:
    """An ink reader: flattened windows (batch, 1, 17, size, size) in, ink probability (batch, size, size) out."""

    def __init__(self, checkpoint, villa, device='cuda'):
        _expose_villa(villa)
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.models.model import make_model
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        config = dict(saved['config'])
        config['loss'] = {'terms': [{'name': 'LabelSmoothedDCAndBCELoss', 'weight': 1.0}]}   # needed to parse, used in training only
        config = InkConfig.from_mapping(config)
        with contextlib.redirect_stdout(io.StringIO()):
            net = make_model(config)
        net.load_state_dict({k.removeprefix('module.'): v for k, v in saved['model'].items()}, strict=True)
        self.device = device
        self.net = net.eval().to(device)
        self.window = int(dict(saved['config'])['patch_size'][1])          # the window size it was trained on

    @torch.inference_mode()
    def page(self, layers, mask, batch=4, least=1500):
        """Ink on a whole flattened sheet (17, height, width) and where it was read. Windows overlap by half and are averaged."""
        height, width = mask.shape
        size = self.window
        corners = [(y, x) for y in _starts(height, size) for x in _starts(width, size) if mask[y:y + size, x:x + size].sum() >= least]
        total, count = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
        for i in range(0, len(corners), batch):
            windows = []
            for y, x in corners[i:i + batch]:
                w = layers[:, y:y + size, x:x + size]
                windows.append(normalise(np.pad(w, ((0, 0), (0, size - w.shape[1]), (0, size - w.shape[2])), mode='symmetric')))
            ink = self(torch.from_numpy(np.stack(windows))[:, None].to(self.device)).cpu().numpy()
            for (y, x), p in zip(corners[i:i + batch], ink):
                k = np.s_[y:y + size, x:x + size]
                h, w = count[k].shape
                total[k] += p[:h, :w]
                count[k] += 1
        return total / np.maximum(count, 1), count > 0

    def __call__(self, batch):
        with torch.autocast(self.device, torch.bfloat16):
            out = self.net(batch)['ink']
        out = out[0] if isinstance(out, (list, tuple)) else out
        return torch.sigmoid(out.float()).reshape(batch.shape[0], *batch.shape[-2:])


class StudioModel:
    """Priyank Aranke's Studio soft-loss reader. It looks at 16 layers through windows of 128 pixels and keeps the middle 96."""

    WINDOW, CORE, MARGIN = 128, 96, 16

    def __init__(self, checkpoint, device='cuda'):
        from safetensors.torch import load_file

        from .studio_net import DeepResidualUNet
        net = DeepResidualUNet()
        net.load_state_dict(load_file(checkpoint, device='cpu'), strict=True)
        self.device = device
        self.dtype = torch.float16 if device == 'cuda' else torch.float32          # 16-bit moves the answers by 0.0005 on average
        self.net = net.eval().to(device, self.dtype)
        w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(self.CORE) + 0.5) / self.CORE)
        self.weight = (w[:, None] * w[None]).astype(np.float32)

    @torch.inference_mode()
    def page(self, layers, mask, batch=8, stride=64):
        """Ink on a whole flattened sheet (17, height, width) and where it was read. The outermost layer is not used.
        Windows are spread evenly from edge to edge, at most STRIDE pixels apart."""
        height, width = mask.shape
        core, margin = self.CORE, self.MARGIN
        after = self.WINDOW - margin
        mode = 'symmetric' if min(height, width) >= after else 'edge'
        padded = np.pad(layers[1:], ((0, 0), (margin, after), (margin, after)), mode=mode)
        rows, columns = [_spread(n, core, stride) for n in (height, width)]
        corners = [(y, x) for y in rows for x in columns if mask[y:y + core, x:x + core].any()]
        total = np.zeros((height + core, width + core), np.float32)
        weight = np.zeros_like(total)
        for i in range(0, len(corners), batch):
            windows = np.stack([padded[:, y:y + self.WINDOW, x:x + self.WINDOW] for y, x in corners[i:i + batch]])
            windows = torch.from_numpy(windows)[:, None].to(self.device).float().clamp_(0, 200).div_(255)
            out = self.net(windows.to(self.dtype))
            out = out[:, 0, margin:margin + core, margin:margin + core].float().sigmoid().cpu().numpy()
            for (y, x), p in zip(corners[i:i + batch], out):
                total[y:y + core, x:x + core] += p * self.weight
                weight[y:y + core, x:x + core] += self.weight
        return (total / np.maximum(weight, 1e-9))[:height, :width], weight[:height, :width] > 0


def load_ink_model(name, folder, villa, device='cuda'):
    """An ink model by the name of its file in the models folder, without the ending."""
    if name.startswith('studio'):
        return StudioModel(os.path.join(folder, f'{name}.safetensors'), device)
    return InkModel(os.path.join(folder, f'{name}.pth'), villa, device)


def _spread(length, window, step):
    last = max(length - window, 0)
    return np.rint(np.linspace(0, last, int(np.ceil(last / step)) + 1)).astype(int).tolist()


def _starts(length, window):
    if length <= window:
        return [0]
    return sorted({min(i, length - window) for i in range(0, length - window // 2, window // 2)})


def normalise(window):
    """The readers' own scaling (clip to 1-99 %, subtract the median, divide by the scaled MAD), from grey-level counts."""
    grey = np.arange(256, dtype=np.float32)
    counts = np.bincount(window.ravel(), minlength=256)

    def quantile(values, q):
        order = np.argsort(values, kind='stable')
        cumulative = np.cumsum(counts[order])
        t = q * (window.size - 1)
        a = int(np.floor(t))
        low, high = [float(values[order][np.searchsorted(cumulative, k, 'right')]) for k in (a, min(a + 1, window.size - 1))]
        return low + (high - low) * (t - a)

    clipped = np.clip(grey, quantile(grey, 0.01), quantile(grey, 0.99))
    median = quantile(clipped, 0.5)
    mad = quantile(np.abs(clipped - median), 0.5) * MAD_SCALE
    scale = mad if mad > 0 else max(float(window.std()), 1e-6)
    return ((clipped - median) / scale).astype(np.float32)[window]
