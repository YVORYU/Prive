"""Training channels. '+' means alternatives; '>' means ordered composition.

The bare 'jpeg' token intentionally retains historical DCT truncation semantics.
Use 'jpeg_real(75)' for actual JPEG, or 'revision' for the 12-channel preset.
"""

import re

import torch
from torch import nn

from noise_layers.identity import Identity
from noise_layers.jpeg_compression import JpegCompression
from noise_layers.noiser import Noiser
from noise_layers.quantization import Quantization
from noise_layers.real_jpeg import RealJpeg, UInt8RoundTrip
from noise_layers.resize import Resize


class ChannelSequence(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, encoded_and_cover):
        for layer in self.layers:
            encoded_and_cover = layer(encoded_and_cover)
        return encoded_and_cover


class PerImageQuantization(nn.Module):
    """Match evaluation's per-image min/max, rather than batch-wide extrema."""

    def __init__(self, device):
        super().__init__()
        self.quant = Quantization(device)

    def forward(self, encoded_and_cover):
        image, cover = encoded_and_cover
        values = []
        for sample in image.split(1):
            # The historical transform divides by the range. Its continuous
            # extension for a constant input is identity, not NaN.
            values.append(sample if float(sample.detach().max() - sample.detach().min()) == 0
                          else self.quant((sample, cover))[0])
        return torch.cat(values), cover


REVISION_CHANNEL_NAMES = (
    'clean', 'dct', 'resize', 'quant', 'mixed', 'jpeg50', 'jpeg75', 'jpeg90',
    'resize08', 'resize12', 'resize_jpeg75', 'jpeg75_resize',
)


def build_revision_noiser(device):
    """Uniform channel-family sampling; not a claim of identical trial seeds."""
    dct = JpegCompression(device)
    resize = Resize((0.8, 1.2))
    quant = PerImageQuantization(device)
    layers = [
        Identity(), dct, resize, quant, Noiser([dct, resize, quant], device),
        RealJpeg(50), RealJpeg(75), RealJpeg(90),
        Resize((0.8, 0.8)), Resize((1.2, 1.2)),
        ChannelSequence([Resize((0.8, 0.8)), RealJpeg(75)]),
        ChannelSequence([RealJpeg(75), Resize((0.8, 0.8))]),
    ]
    noiser = Noiser(layers, device, preprocess=UInt8RoundTrip())
    noiser._layer_names = list(REVISION_CHANNEL_NAMES)
    return noiser


def _parse_channel(command, device):
    # Import lazily: noise_argparser itself imports the historical crop layers.
    from noise_argparser import parse_crop, parse_cropout, parse_dropout, parse_resize

    if command in ('identity', 'clean'):
        return Identity()
    if command in ('jpeg', 'dct'):
        return JpegCompression(device)
    if command == 'quant':
        return Quantization(device)
    match = re.fullmatch(r'jpeg_real\((\d+)(?:,(\d+))?(?:,([012]))?\)', command)
    if match:
        low, high, subsampling = match.groups()
        return RealJpeg(int(low), int(high) if high is not None else None,
                        int(subsampling) if subsampling is not None else 2)
    for prefix, parser in [('cropout(', parse_cropout), ('crop(', parse_crop),
                           ('dropout(', parse_dropout), ('resize(', parse_resize)]:
        if command.startswith(prefix) and command.endswith(')'):
            # Parsers retain the historical syntax, but reject trailing garbage.
            if command.count('(') != command.count(')'):
                break
            layer = parser(command)
            if isinstance(layer, Resize):
                if not 0 < layer.resize_ratio_min <= layer.resize_ratio_max:
                    raise ValueError('Resize ratios must satisfy 0 < min <= max')
            return layer
    raise ValueError('Unsupported noise channel: {!r}'.format(command))


def build_noiser(configuration, device):
    configuration = configuration.replace(' ', '')
    if configuration == 'revision':
        return build_revision_noiser(device)
    alternatives = []
    for branch in configuration.split('+'):
        if not branch or any(not part for part in branch.split('>')):
            raise ValueError('Noise configuration contains an empty channel')
        layers = [_parse_channel(part, device) for part in branch.split('>')]
        alternatives.append(layers[0] if len(layers) == 1 else ChannelSequence(layers))
    return Noiser(alternatives, device)
