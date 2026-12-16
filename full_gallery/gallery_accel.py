"""Optional FP32 acceleration for building the local gallery, separate from the coursework."""
import atexit
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from image_encoder import ImageEncoder
from text_encoder import TextEncoder

ROOT = Path(__file__).resolve().parents[1]


def _prepare_local_cuda():
    """Use the optional project-local CuPy installation for this process only."""
    local = ROOT / '.full_gallery' / 'accel'
    if not local.is_dir():
        return
    if os.name == 'nt':
        # NVRTC on Windows cannot resolve the course folder's Chinese path.
        if not str(local).isascii():
            import _winapi
            temp = Path(tempfile.mkdtemp(prefix='clip-cuda-'))
            alias = temp / 'lib'
            _winapi.CreateJunction(str(local), str(alias))
            atexit.register(temp.rmdir)
            atexit.register(alias.rmdir)  # Remove the junction only, never its target.
            local = alias
        runtime = local / 'nvidia' / 'cuda_runtime'
        if runtime.is_dir():
            os.environ['CUDA_PATH'] = str(runtime)
        # This machine also has compatible NVIDIA libraries alongside Resolve.
        extra = Path(os.environ['ProgramFiles']) / 'Blackmagic Design' / 'DaVinci Resolve'
        for path in (extra, runtime / 'bin'):
            if path.is_dir():
                os.environ['PATH'] = str(path) + os.pathsep + os.environ['PATH']
                atexit.register(os.add_dll_directory(str(path)).close)
        os.environ.setdefault('CUPY_GPU_MEMORY_LIMIT', str(1500 * 1024**2))
    sys.path.insert(0, str(local))


def accelerate(model):
    """Reuse the student's encoders on device arrays. Return batches to the CPU."""
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
    os.environ['CUPY_TF32'] = '0'
    _prepare_local_cuda()
    try:
        import cupy as cp
    except ImportError as exc:
        raise SystemExit(f'--gpu needs CuPy and compatible CUDA libraries. '
                         f'Omit --gpu for the NumPy path.\n{exc}') from exc

    weights = {key: cp.asarray(value) for key, value in model.weights.items()}
    visual, textual = ImageEncoder(weights), TextEncoder(weights)
    # Equivalent to the provided scalar math.erf, with the same float32 rounding point.
    gelu = cp.ElementwiseKernel(
        'float32 x', 'float32 y',
        'float e = (float)erf((double)x / sqrt(2.0)); y = 0.5f * x * (1.0f + e);',
        'gallery_gelu')
    for block in visual.blocks + textual.blocks:
        block.gelu = gelu

    def encode(kind, inputs):
        # Keep EOT indices on the host for the provided Python search loop.
        out = textual(inputs) if kind == 'text' else visual(cp.asarray(inputs))
        return cp.asnumpy(out)

    cases = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))['gallery']
    with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
        tokens = model.preprocess_text([r['text'] for r in cases])
        np.testing.assert_array_equal(tokens, ref['tokens'])
        pixels = np.concatenate([model.preprocess_image(ROOT / 'demo_data' / r['image']) for r in cases])
        for kind, inputs in [('text', tokens), ('image', pixels)]:
            computed = encode(kind, inputs)
            expected = ref[kind + '_embeddings']
            np.testing.assert_allclose(computed, expected, rtol=5e-4, atol=5e-5)
            print('PASS: GPU', kind, 'max abs error', float(np.abs(computed - expected).max()), flush=True)
    return encode
