# ValConvNet

PyTorch research toolkit for structured channel interactions inspired by the planar algebra of geometric valuations. Adapted from the V3 pilot. Python 3.10+, PyTorch 2.2+.

## Install from a local checkout

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

## Quick start

```python
import torch
from valconvnet import create_model, ValConv2d, params

model = create_model('alt', num_classes=10, width=12)
x = torch.rand(4, 3, 32, 32)
logits = model(x)
print(logits.shape, params(model))
loss = torch.nn.functional.cross_entropy(logits, torch.arange(4))
loss.backward()

layer = ValConv2d(1, 8, k=3, kind='dual')
print(layer(x).shape)  # [4, 24, 32, 32]
```

`ValConv2d(i, o, k=3, stride=1, kind='conv', table_seed=17)` takes 3*i channels and returns 3*o, grouped by component. Use odd kernels. For conv the block rows are (A,0,0), (B,A,0), (C,πB/2,A). Product reverses component order and kernel order. Dual is a five-block learned Toeplitz extension. Other layer controls: tri, shuffle, random. Random tables are fixed buffers, not necessarily associative. Set torch.manual_seed separately for initialization.

Classifier inputs are NCHW RGB; use [0,1] for threshold lifts. In addition to layer names: alt alternates conv/product in residual branches; jet uses a derivative-based activation; hard, soft and zero compare added descriptor channels; dense uses the same width; dense_matched and dense_dual search for the nearest parameter count to conv and dual respectively. Width doubles across three stages. Outputs are raw logits.

## Historical benchmark

```bash
python -m pip install -e ".[bench]"
V3_MODE=smoke python examples/benchmark_v3.py
```

PowerShell: `$env:V3_MODE='smoke'; python examples/benchmark_v3.py`. Set the mode explicitly: the default is pilot. Full includes CIFAR-10 and may download data. Output directory: V3_OUT (default results). The original standalone V3 script retains its own model definitions for historical reproducibility; changes to the package do not affect that script.

## Scope

Dense kernel assembly does not guarantee faster execution. RGB channels are not intrinsic volumes. This is not a general manifold convolution or a guarantee of equivariance. Synthetic labels can correlate with area and perimeter; high accuracy alone is not evidence of topological reasoning. No pretrained weights or claims of superiority. The included benchmark is exploratory, not a corrected confirmatory protocol.
