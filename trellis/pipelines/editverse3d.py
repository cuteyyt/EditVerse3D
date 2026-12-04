"""Two-stage EditVerse3D sampling shared by the CLI and Gradio app."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from demo.progress import steps
from trellis import inference_common as C
from trellis.modules.editverse3d_align import align_src_to_tgt_coords
from trellis.modules.editverse3d_mask import bbox_continuous_to_int, build_dense_mask, build_sparse_mask


def seed_sampling(seed):
    """Restore the per-stage noise sequence used for checkpoint inference."""
    torch.manual_seed(seed)
    # Fixed bbox scale and shift each consumed three CPU draws before noise.
    # Preserve that sequence while using the supplied edit box unchanged.
    torch.empty(3).uniform_(1.2, 1.2)
    torch.empty(3).uniform_(0.0, 0.0)


def ss_condition(source, bbox, device="cuda"):
    source = torch.as_tensor(source, dtype=torch.float32, device=device).unsqueeze(0)
    lo, hi = bbox_continuous_to_int(torch.as_tensor(bbox[0], dtype=torch.float32), torch.as_tensor(bbox[1], dtype=torch.float32), 16)
    mask = build_dense_mask(lo, hi, 16).unsqueeze(0).unsqueeze(0).float().to(device)
    return source, mask


def slat_condition(feats, coords, target_coords, bbox, normalization):
    device = target_coords.device
    feats = torch.as_tensor(feats, dtype=torch.float32, device=device)
    coords = torch.as_tensor(coords, dtype=torch.int32, device=device)
    feats = C.normalize_slat(feats, normalization)
    aligned = align_src_to_tgt_coords(feats, coords, target_coords, resolution=64)
    lo, hi = bbox_continuous_to_int(torch.as_tensor(bbox[0], dtype=torch.float32), torch.as_tensor(bbox[1], dtype=torch.float32), 64)
    mask = build_sparse_mask(lo, hi, target_coords).unsqueeze(1).float()
    return aligned, mask


def sampling_progress(progress, message):
    """Report a step only after its CUDA stream reaches the recorded event."""
    def report(done, total):
        event = None
        if done:
            event = torch.cuda.Event()
            event.record()
        steps(progress, message, done, total, ready=event)
    return report


@torch.no_grad()
def sample_ss(flow, sampler, source, mask, cond, neg_cond, progress_callback=None):
    # Preserve the original CPU noise draw before moving it to CUDA.
    noise = torch.randn(1, flow.out_channels, 16, 16, 16).to(source.device)

    def model_fn(x_t, t, cond_arg, **kwargs):
        return flow(torch.cat([x_t, source, mask], dim=1), t, cond_arg, **kwargs)

    return sampler.sample(model_fn, noise=noise, cond=cond, neg_cond=neg_cond,
                          **C.sampler_params(), verbose=False, progress_callback=progress_callback).samples


@torch.no_grad()
def sample_slat(flow, sampler, coords, source, mask, cond, neg_cond, normalization, progress_callback=None):
    noise = C.make_slat_noise(coords, flow.out_channels)

    def model_fn(x_t, t, cond_arg, **kwargs):
        return flow(x_t.replace(torch.cat([x_t.feats, source, mask], dim=1)),
                    t, cond_arg, **kwargs)

    result = sampler.sample(model_fn, noise=noise, cond=cond, neg_cond=neg_cond,
                            **C.sampler_params(), verbose=False, progress_callback=progress_callback).samples
    return C.denormalize_slat(result, normalization)


class EditVerse3DPipeline:
    """Keep reusable models on CPU between stages and GPU requests."""

    def __init__(self, ss_config, slat_config, ss_run, slat_run,
                 ss_step=20000, slat_step=12500, ema=False):
        self.ss_config, self.slat_config = Path(ss_config), Path(slat_config)
        self.ss_run, self.slat_run = Path(ss_run), Path(slat_run)
        self.ss_step, self.slat_step, self.ema = ss_step, slat_step, ema
        self._models = {}
        self._dinov2_transform = None
        self.rembg_session = None
        for config, root, step in ((self.ss_config, self.ss_run, ss_step),
                                    (self.slat_config, self.slat_run, slat_step)):
            if not config.is_file():
                raise FileNotFoundError(config)
            checkpoint = root / "ckpts" / f"denoiser{C.ckpt_suffix(step, ema)}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
        self.normalization = C.load_slat_normalization()

    def _model(self, key, loader):
        if key not in self._models:
            # Native TRELLIS loads its models before seeding inference.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                self._models[key] = loader()
        return self._models[key].cuda().eval()

    def _offload(self):
        for model in self._models.values():
            model.cpu()
        gc.collect()
        torch.cuda.empty_cache()

    def preprocess_image(self, input: Image.Image) -> torch.Tensor:
        """Use the training reference crop and float alpha-composited RGB."""
        from trellis.utils.custom import preprocess_cond_image

        has_alpha = False
        if input.mode == 'RGBA':
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        if has_alpha:
            output = input
        else:
            import rembg

            input = input.convert('RGB')
            max_size = max(input.size)
            scale = min(1, 1024 / max_size)
            if scale < 1:
                input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
            if getattr(self, 'rembg_session', None) is None:
                self.rembg_session = rembg.new_session('u2net')
            output = rembg.remove(input, session=self.rembg_session)
        return preprocess_cond_image(output.convert("RGBA"), image_size=518)[0]

    def settings(self):
        sampler = C.sampler_params()
        sampler["cfg_interval"] = list(sampler["cfg_interval"])
        return {"ss_config": str(self.ss_config.resolve()), "slat_config": str(self.slat_config.resolve()),
                "ss_run": str(self.ss_run.resolve()), "slat_run": str(self.slat_run.resolve()),
                "ss_step": self.ss_step, "slat_step": self.slat_step, "ema": self.ema,
                "sampler": sampler, "reference_preprocessing": "trellis_training",
                "noise_initialization": "editverse3d_per_stage"}

    @torch.no_grad()
    def run(self, source, bbox, image, output_dir, seed=42, progress=print):
        """Input SLat features are raw; saved output SLat is also raw."""
        from trellis.utils.custom import encode_image
        from trellis.utils.ss_decode import load_ss_decoder, coords_from_ss_latent

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            progress("Encoding reference image")
            if "dinov2" not in self._models:
                dino, self._dinov2_transform = C.load_dinov2()
                self._models["dinov2"] = dino
            dino = self._models["dinov2"].cuda()
            with Image.open(image) as reference:
                reference = self.preprocess_image(reference)
            cond = encode_image(reference.unsqueeze(0), dino, self._dinov2_transform)
            neg_cond = torch.zeros_like(cond)
            self._offload()

            progress("Loading sparse structure (SS) model")
            flow = self._model("ss", lambda: C.load_denoiser(
                self.ss_config, self.ss_run, self.ss_step, self.ema))
            src_ss, mask = ss_condition(source[0], bbox)
            seed_sampling(seed)
            ss = sample_ss(flow, C.make_sampler(), src_ss, mask, cond, neg_cond,
                           sampling_progress(progress, "Sampling sparse structure (SS)"))
            if not torch.isfinite(ss).all().item():
                raise RuntimeError("SS produced non-finite latent values")
            C.save_ss_latent(output_dir, ss)
            del src_ss, mask
            self._offload()

            progress("Decoding predicted SS coordinates")
            decoder = self._model("ss_decoder", load_ss_decoder)
            coords, _ = coords_from_ss_latent(ss, decoder)
            del ss
            self._offload()
            if not len(coords):
                raise RuntimeError("SS predicted no occupied voxels; try another box, reference image, or seed")

            progress("Loading appearance (SLat) model")
            flow = self._model("slat", lambda: C.load_denoiser(
                self.slat_config, self.slat_run, self.slat_step, self.ema,
                self.normalization))
            aligned, mask = slat_condition(source[1], source[2], coords[:, 1:], bbox, self.normalization)
            seed_sampling(seed)
            slat = sample_slat(flow, C.make_sampler(), coords, aligned, mask,
                               cond, neg_cond, self.normalization,
                               sampling_progress(progress, "Sampling appearance (SLat)"))
            if not torch.isfinite(slat.feats).all().item():
                raise RuntimeError("SLat produced non-finite latent values")
            C.save_slat_latent(output_dir, slat)
            del slat, coords, aligned, mask, cond, neg_cond
            torch.cuda.synchronize()
            performance = {"seconds": time.perf_counter() - started,
                           "peak_torch_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                           "gpu": torch.cuda.get_device_name()}
            progress("Two-stage inference complete")
            return performance
        finally:
            self._offload()
