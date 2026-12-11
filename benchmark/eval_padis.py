"""HFS-SDE official PC sampler, PaDIS sample adapter. No training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OFFICIAL = HERE / 'official'
COMMIT = 'e086cb97425d636bddd3151ac0843a811c9ac932'
BASE = Path('/mnt/SSD2/wsy/External-MRI-Diffusion')
DEFAULT_DATA = BASE / 'benchmark/T1FLAIR/R7/sample_26/sample_26.npz'
DEFAULT_CKPT = ROOT / 'baselines/hfs_knee/hfs_knee_ckpt/checkpoint_190.pth'
DEFAULT_OUT = BASE / 'recon/HFS-SDE/T1FLAIR/R7/sample_26'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['check', 'recon'], default='check')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--normalization', choices=['author-full', 'acquired-only'], default='author-full')
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.out = args.out.resolve()
    if not (OFFICIAL / 'UPSTREAM_COMMIT').is_file() or (OFFICIAL / 'UPSTREAM_COMMIT').read_text().strip() != COMMIT:
        raise RuntimeError('Run bash benchmark/setup_official.sh first.')
    if args.mode == 'recon' and any((args.out / n).exists() for n in ('recon_complex.npy', 'recon_mag.npy', 'metadata.json')):
        raise FileExistsError('Output already exists; specify a different --out.')
    # Official code has top-level imports and cwd-relative mask paths.
    sys.path.insert(0, str(OFFICIAL))
    os.chdir(OFFICIAL)
    import numpy as np
    import torch
    from scipy.io import loadmat
    from configs.hfssde.ddpm_continuous import get_config
    from models import ddpm, model_utils as mutils  # register official DDPM
    import sde_lib
    import sampling
    from utils import utils as U

    for module in (ddpm, mutils, sde_lib, sampling, U):
        assert Path(module.__file__).resolve().is_relative_to(OFFICIAL), module.__file__
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the current HFS environment.')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU using CUDA_VISIBLE_DEVICES.')
    device = torch.device('cuda:0')

    def seed_all():
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    def finite(x, name, shape=None):
        if shape is not None and tuple(x.shape) != tuple(shape):
            raise RuntimeError(f'{name}: expected {shape}, got {tuple(x.shape)}')
        if not torch.isfinite(x).all().item():
            raise RuntimeError(f'{name}: nonfinite values')

    seed_all()
    print('Official source:', COMMIT, flush=True)
    print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__, flush=True)
    with np.load(args.data, allow_pickle=False) as d:
        y = np.asarray(d['ksp_und'])
        maps = np.asarray(d['s_map'])
        mask = np.asarray(d['mask_7']).squeeze()
        protected = np.asarray(d['hfs_train_mask']).squeeze()
        scale = float(d['hfs_reference_scale']) if args.normalization == 'author-full' else None
    if y.ndim != 3 or y.shape != maps.shape or y.shape[-2:] != (384, 384):
        raise ValueError(f'Unexpected k-space/maps shapes: {y.shape}, {maps.shape}')
    if not np.iscomplexobj(y) or not np.iscomplexobj(maps):
        raise ValueError('Expected complex k-space and sensitivity maps.')
    if not np.isfinite(y).all() or not np.isfinite(maps).all():
        raise ValueError('Nonfinite input data.')
    h, w = y.shape[-2:]
    if mask.shape != (h, w) or protected.shape != (h, w):
        raise ValueError('Mask shape mismatch.')
    if not np.isin(mask, [0, 1]).all() or not np.isin(protected, [0, 1]).all():
        raise ValueError('Non-binary mask.')
    mask = mask.astype(bool)
    protected = protected.astype(bool)
    old_mask = loadmat(OFFICIAL / 'mask/low_frequency_acs16.mat')['mask'].squeeze()
    expected_old = np.zeros((320, 320), dtype=bool)
    expected_old[:, 152:168] = True
    if not np.array_equal(old_mask, expected_old):
        raise ValueError('Official mask geometry is not the expected ACS16 columns.')
    expected = np.zeros((h, w), dtype=bool)
    expected[:, w//2-8:w//2+8] = True
    if not np.array_equal(protected, expected) or np.any(protected & ~mask):
        raise ValueError('HFS ACS16 geometry/coverage failed.')
    if np.any(y[:, ~mask] != 0):
        raise ValueError('Undersampled input contains nonzero unmeasured data.')
    if args.normalization == 'acquired-only':
        # Explicit alternative, not the original author's full-kspace normalization.
        scale = 1.5 * float(np.std(y[:, mask]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'Invalid normalization scale: {scale}')
    if args.normalization == 'author-full':
        print('WARNING: author-full normalization uses a scale precomputed from full k-space.')
    print('Data:', args.data, 'shape:', y.shape, 'R:', mask.size / mask.sum(), 'scale:', scale, flush=True)

    config = get_config()
    config.device = device
    config.data.image_size = h
    config.sampling.datashift = 'head'
    config.sampling.acc = '7'
    config.sampling.batch_size = 1
    config.seed = args.seed
    shape = (1, 2, h, w)
    # Model is not EMA-swapped: official run_lib.sample loads model state and
    # restores EMA state but does not copy EMA parameters into the network.
    model = mutils.create_model(config)
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu')
    if 'model' not in checkpoint:
        raise ValueError('Checkpoint does not have a model state.')
    first = checkpoint['model']['module.all_modules.2.weight']
    if tuple(first.shape) != (128, 2, 3, 3):
        raise ValueError(f'Not the expected two-channel C128 checkpoint: {first.shape}')
    step = int(checkpoint['step'])
    result = model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.eval().requires_grad_(False)
    print('Strict load passed:', result, 'step:', step, 'parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    digest = sha256(args.checkpoint)
    print('Checkpoint SHA256 (identity, not proof of official provenance):', digest, flush=True)

    y_raw = torch.from_numpy(y).unsqueeze(0).to(device)
    smap = torch.from_numpy(maps).unsqueeze(0).to(device)
    atb_mask = torch.from_numpy(mask)[None, None].to(device, dtype=torch.complex128)
    train_mask = torch.from_numpy(protected)[None, None].to(device, dtype=torch.complex128)
    atb = y_raw / scale
    csm = U.c2r(smap).float()
    atb_to_image = U.c2r(U.Emat_xyt_complex(atb, True, smap, 1.0)).float()
    finite(atb_to_image, 'adjoint image', shape)
    sde = sde_lib.HFS_SDE(config)
    # Only replace the geometry-dependent mask; retain original SDE implementation.
    sde.mask = train_mask
    score_fn = mutils.get_score_fn(sde, model, train=False, continuous=config.training.continuous)
    sampler = sampling.get_sampling_fn(config, sde, shape, U.get_data_inverse_scaler(config), 1e-3, atb_mask, train_mask)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        # Test actual official operator against centered orthonormal FFT convention.
        def fftc(x):
            return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2,-1)), norm='ortho'), dim=(-2,-1))
        def ifftc(x):
            return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2,-1)), norm='ortho'), dim=(-2,-1))
        def rel(a, b):
            return float((torch.linalg.norm(a-b) / torch.linalg.norm(b).clamp_min(1e-12)).item())
        xc = U.r2c(atb_to_image)
        e_fwd = rel(U.Emat_xyt_complex(xc, False, smap, atb_mask), fftc(xc*smap)*atb_mask)
        e_adj = rel(U.Emat_xyt_complex(atb, True, smap, 1.0), (ifftc(atb)*smap.conj()).sum(1, keepdim=True))
        print('Official operator errors:', e_fwd, e_adj, flush=True)
        if max(e_fwd, e_adj) >= 1e-5:
            raise RuntimeError('Official operator validation failed.')
        if args.mode == 'check':
            for tv in (1.0, 0.5, 0.01):
                t = torch.full((1,), tv, device=device)
                score = score_fn(atb_to_image, t)
                finite(score, f'score t={tv}', shape)
                print(f'Score t={tv}: {tuple(score.shape)}, mean_abs={score.abs().mean().item():.6g}', flush=True)
            # One original predictor-corrector iteration using original initialization.
            seed_all()
            z = sde.prior_sampling(shape).to(device)
            low = U.c2r(U.Emat_xyt_complex(atb*train_mask, True, U.r2c(csm), 1.0)).float()
            x = low + U.c2r(U.ifft2c_2d((1-train_mask)*U.fft2c_2d(U.r2c(z)))).float()
            t = torch.ones((1,), device=device)
            corr = sampling.get_corrector(config.sampling.corrector)(sde, score_fn, atb_mask, train_mask, config.sampling.snr, config.sampling.corrector_mse, config.sampling.fft, config.sampling.n_steps_each)
            pred = sampling.get_predictor(config.sampling.predictor)(sde, score_fn, atb_mask, train_mask, config.sampling.probability_flow)
            x, xm = corr.update_fn(x, t, atb, csm)
            finite(x, 'corrector output', shape)
            finite(xm, 'corrector mean', shape)
            x, xm = pred.update_fn(x.float(), t, atb, csm)
            finite(x, 'predictor output', shape)
            finite(xm, 'predictor mean', shape)
            print('Original PC one-step smoke test passed.', flush=True)
            print('Peak allocated GiB:', torch.cuda.max_memory_allocated()/1024**3, flush=True)
            print('ALL CHECKS PASSED. No full reconstruction was started.', flush=True)
            return
        # Do not change the original 1000-step sampler; log forward calls via hook.
        seed_all()
        calls = [0]
        def progress(_module, _inputs, _output):
            calls[0] += 1
            if calls[0] % 100 == 0:
                print(f'Score calls: {calls[0]}', flush=True)
        handle = model.register_forward_hook(progress)
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            recon, nfe = sampler(model, atb, atb_to_image, csm)
            torch.cuda.synchronize()
        finally:
            handle.remove()
        elapsed = time.perf_counter() - start
        finite(recon, 'reconstruction', shape)
        recon_original_scale = (U.r2c(recon).squeeze() * scale).detach().cpu().numpy().astype(np.complex64)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / 'recon_complex.npy', recon_original_scale)
    np.save(args.out / 'recon_mag.npy', np.abs(recon_original_scale))
    meta = dict(upstream_commit=COMMIT, checkpoint=str(args.checkpoint), checkpoint_sha256=digest,
                checkpoint_step=step, checkpoint_provenance='unverified', weights='model (official sampling entry)',
                data=str(args.data), data_mode='head (PaDIS NPZ adapter)', image_size=h, coils=int(y.shape[0]),
                actual_R=float(mask.size/mask.sum()), normalization=args.normalization, scale=scale,
                seed=args.seed, train_acs=16, sampling_acs=24, sampling_mask='PaDIS mask_7',
                steps=int(sde.N), nfe=int(nfe), observed_score_calls=calls[0],
                predictor=config.sampling.predictor, corrector=config.sampling.corrector, snr=float(config.sampling.snr),
                mse=float(config.sampling.mse), corrector_mse=float(config.sampling.corrector_mse),
                sampling_seconds=elapsed, peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                official_forward_relative_error=e_fwd, official_adjoint_relative_error=e_adj)
    (args.out / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(meta, indent=2), flush=True)
    print('Saved original-scale reconstruction:', args.out, flush=True)


if __name__ == '__main__':
    main()
