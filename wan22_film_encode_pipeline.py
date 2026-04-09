#!/usr/bin/env python3
import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download JiaMao/film and encode per-chunk txt/mp4 with "
            "Wan2.2 5B text encoder + video VAE encoder."
        )
    )
    parser.add_argument(
        "--dataset-repo",
        default="JiaMao/film",
        help="Hugging Face dataset repo id.",
    )
    parser.add_argument(
        "--dataset-root",
        default="/home/efs/mjw29/JiaMao/film",
        help="Local dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default="/home/efs/mjw29/JiaMao/film_wan22_5b_vectors",
        help="Output root that mirrors dataset folder structure.",
    )
    parser.add_argument(
        "--weights-repo",
        default="Wan-AI/Wan2.2-TI2V-5B",
        help="Hugging Face model repo for Wan2.2 TI2V 5B weights.",
    )
    parser.add_argument(
        "--weights-dir",
        default="/home/efs/mjw29/Wan2.2-TI2V-5B",
        help="Local directory for Wan2.2 5B required checkpoints.",
    )
    parser.add_argument(
        "--wan-repo",
        default="/home/efs/cy/WAN_inference/Wan2.2",
        help="Local Wan2.2 code repository path.",
    )
    parser.add_argument(
        "--t5-fallback-checkpoint",
        default="/home/efs/cy/WAN_inference/WAN2.2-27B/T2V_A14B_weights/models_t5_umt5-xxl-enc-bf16.pth",
        help="Fallback T5 encoder checkpoint path if not in 5B weight dir.",
    )
    parser.add_argument(
        "--tokenizer-fallback-dir",
        default="/home/efs/cy/WAN_inference/Wan2.2-TI2V-5B/google/umt5-xxl",
        help="Fallback tokenizer dir if not in 5B weight dir.",
    )
    parser.add_argument(
        "--max-text-tokens",
        type=int,
        default=2048,
        help="Tokenizer truncation/padding max length.",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=24.0,
        help="Target sampling fps for video frames.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=121,
        help="Maximum sampled frames per video chunk before VAE encoding.",
    )
    parser.add_argument(
        "--spatial-multiple",
        type=int,
        default=16,
        help="Spatial dimensions are center-cropped to multiples of this number.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for encoding.",
    )
    parser.add_argument(
        "--text-dtype",
        default="bfloat16",
        choices=["float32", "bfloat16"],
        help="Text encoder dtype.",
    )
    parser.add_argument(
        "--vae-dtype",
        default="bfloat16",
        choices=["float32", "bfloat16"],
        help="VAE encoder dtype.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token. If omitted, uses HF_TOKEN/HUGGINGFACE_TOKEN env var.",
    )
    parser.add_argument(
        "--skip-dataset-download",
        action="store_true",
        help="Skip dataset download and only use local dataset root.",
    )
    parser.add_argument(
        "--skip-weights-download",
        action="store_true",
        help="Skip weights download and only use local weights dir.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-encode files even if output vectors already exist.",
    )
    parser.add_argument(
        "--download-max-workers",
        type=int,
        default=2,
        help="Max concurrent workers for Hugging Face snapshot downloads.",
    )
    parser.add_argument(
        "--download-retries",
        type=int,
        default=30,
        help="Retry count for rate-limited (429) download failures.",
    )
    parser.add_argument(
        "--download-retry-sleep",
        type=int,
        default=20,
        help="Base sleep seconds between 429 retries (linear backoff).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=20,
        help="Log progress every N chunk pairs.",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_hf_token(args: argparse.Namespace) -> Optional[str]:
    return args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")


def _is_rate_limited_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "429" in msg
        or "too many requests" in msg
        or "rate limit" in msg
        or "quota" in msg
    )


def _snapshot_download_with_retry(
    *,
    retries: int,
    retry_sleep: int,
    **kwargs,
) -> None:
    from huggingface_hub import snapshot_download

    for attempt in range(1, retries + 2):
        try:
            snapshot_download(**kwargs)
            return
        except Exception as exc:
            if attempt > retries or not _is_rate_limited_error(exc):
                raise
            wait_s = retry_sleep * attempt
            logging.warning(
                "Rate limited during download (attempt %d/%d). Sleeping %ds then retrying.",
                attempt,
                retries + 1,
                wait_s,
            )
            time.sleep(wait_s)


def download_dataset(
    repo_id: str,
    local_dir: Path,
    token: str,
    max_workers: int,
    retries: int,
    retry_sleep: int,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Downloading dataset %s -> %s", repo_id, local_dir)
    _snapshot_download_with_retry(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=token,
        resume_download=True,
        max_workers=max_workers,
        retries=retries,
        retry_sleep=retry_sleep,
    )


def download_weights(
    repo_id: str,
    weights_dir: Path,
    token: Optional[str],
    max_workers: int,
    retries: int,
    retry_sleep: int,
) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns = [
        "Wan2.2_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth",
        "google/umt5-xxl/*",
        "config*.json",
        "configuration*.json",
    ]
    logging.info("Downloading model assets %s -> %s", repo_id, weights_dir)
    _snapshot_download_with_retry(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(weights_dir),
        local_dir_use_symlinks=False,
        allow_patterns=allow_patterns,
        token=token,
        resume_download=True,
        max_workers=max_workers,
        retries=retries,
        retry_sleep=retry_sleep,
    )


def ensure_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        # Symlink may be disallowed on some filesystems.
        import shutil

        shutil.copy2(src, dst)


def ensure_local_assets(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    weights_dir = Path(args.weights_dir)
    t5_checkpoint = weights_dir / "models_t5_umt5-xxl-enc-bf16.pth"
    vae_checkpoint = weights_dir / "Wan2.2_VAE.pth"
    tokenizer_dir = weights_dir / "google" / "umt5-xxl"

    fallback_t5 = Path(args.t5_fallback_checkpoint)
    if not t5_checkpoint.exists() and fallback_t5.exists():
        logging.info("T5 checkpoint missing in 5B dir, linking fallback: %s", fallback_t5)
        ensure_symlink(fallback_t5, t5_checkpoint)

    fallback_tokenizer = Path(args.tokenizer_fallback_dir)
    if not tokenizer_dir.exists() and fallback_tokenizer.exists():
        logging.info(
            "Tokenizer missing in 5B dir, linking fallback tokenizer dir: %s", fallback_tokenizer
        )
        tokenizer_dir.parent.mkdir(parents=True, exist_ok=True)
        if not tokenizer_dir.exists():
            try:
                tokenizer_dir.symlink_to(fallback_tokenizer)
            except OSError:
                import shutil

                shutil.copytree(fallback_tokenizer, tokenizer_dir)

    missing = []
    if not t5_checkpoint.exists():
        missing.append(str(t5_checkpoint))
    if not vae_checkpoint.exists():
        missing.append(str(vae_checkpoint))
    if not tokenizer_dir.exists():
        missing.append(str(tokenizer_dir))

    if missing:
        raise FileNotFoundError(
            "Required Wan2.2 5B assets missing:\n" + "\n".join(missing)
        )

    return t5_checkpoint, vae_checkpoint, tokenizer_dir


@dataclass
class ChunkPair:
    key: str
    rel_stem: Path
    txt_path: Path
    mp4_path: Path


def collect_chunk_pairs(dataset_root: Path) -> List[ChunkPair]:
    txt_map: Dict[str, Path] = {}
    mp4_map: Dict[str, Path] = {}

    for txt in dataset_root.rglob("*.txt"):
        rel = txt.relative_to(dataset_root)
        key = rel.with_suffix("").as_posix()
        txt_map[key] = txt

    for mp4 in dataset_root.rglob("*.mp4"):
        rel = mp4.relative_to(dataset_root)
        key = rel.with_suffix("").as_posix()
        mp4_map[key] = mp4

    keys = sorted(set(txt_map) & set(mp4_map))
    pairs = [
        ChunkPair(
            key=k,
            rel_stem=Path(k),
            txt_path=txt_map[k],
            mp4_path=mp4_map[k],
        )
        for k in keys
    ]
    logging.info(
        "Found %d chunk pairs (txt+mp4). txt-only=%d, mp4-only=%d",
        len(pairs),
        len(set(txt_map) - set(mp4_map)),
        len(set(mp4_map) - set(txt_map)),
    )
    return pairs


def select_device(torch_mod, device_arg: str):
    if device_arg == "cpu":
        return torch_mod.device("cpu")
    if device_arg == "cuda":
        return torch_mod.device("cuda")
    return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")


def select_dtype(torch_mod, name: str):
    if name == "float32":
        return torch_mod.float32
    if name == "bfloat16":
        return torch_mod.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def sample_frame_indices(total_frames: int, src_fps: float, target_fps: float, max_frames: int) -> List[int]:
    if total_frames <= 0:
        return []
    if src_fps <= 0:
        src_fps = target_fps
    step = max(1, int(round(src_fps / target_fps)))
    indices = list(range(0, total_frames, step))
    if len(indices) > max_frames:
        # Uniform downsample to max_frames while preserving order.
        picked = np.linspace(0, len(indices) - 1, num=max_frames)
        indices = [indices[int(round(i))] for i in picked]
    return indices


def center_crop_to_multiple(video_chw_t, multiple: int, torch_mod):
    _, _, h, w = video_chw_t.shape
    h2 = (h // multiple) * multiple
    w2 = (w // multiple) * multiple
    if h2 < multiple or w2 < multiple:
        raise ValueError(f"Video spatial size too small after alignment: {(h, w)}")
    if h2 == h and w2 == w:
        return video_chw_t
    top = (h - h2) // 2
    left = (w - w2) // 2
    return video_chw_t[:, :, top : top + h2, left : left + w2]


def read_video_tensor(mp4_path: Path, target_fps: float, max_frames: int, spatial_multiple: int, torch_mod):
    import decord

    vr = decord.VideoReader(str(mp4_path))
    total = len(vr)
    src_fps = float(vr.get_avg_fps()) if total > 0 else target_fps
    indices = sample_frame_indices(total, src_fps, target_fps, max_frames)
    if not indices:
        raise ValueError(f"No frames sampled from video: {mp4_path}")

    frames = vr.get_batch(indices).asnumpy()  # [T, H, W, C], uint8
    video = torch_mod.from_numpy(frames).permute(3, 0, 1, 2).contiguous().float()
    video = video / 127.5 - 1.0
    video = center_crop_to_multiple(video, spatial_multiple, torch_mod)
    return video, {
        "source_fps": src_fps,
        "sampled_frames": len(indices),
        "source_frames": total,
        "sample_indices": indices,
        "aligned_hw": [int(video.shape[2]), int(video.shape[3])],
    }


def encode_text(text_encoder, text: str, device, max_text_tokens: int, torch_mod):
    tokenizer = text_encoder.tokenizer

    clean_text = tokenizer._clean(text) if tokenizer.clean else text
    raw_ids = tokenizer.tokenizer(
        [clean_text],
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
        padding=False,
    ).input_ids[0]
    raw_token_count = int(raw_ids.shape[0])

    ids, mask = tokenizer(
        [text],
        return_mask=True,
        add_special_tokens=True,
    )
    ids = ids[0]
    mask = mask[0]
    seq_len = int(mask.sum().item())

    trim_ids = ids[:seq_len].unsqueeze(0).to(device)
    trim_mask = mask[:seq_len].unsqueeze(0).to(device)

    with torch_mod.no_grad():
        context = text_encoder.model(trim_ids, trim_mask)[0][:seq_len].detach().cpu()

    text_pack = {
        "input_ids": ids.cpu().to(torch_mod.int64),
        "attention_mask": mask.cpu().to(torch_mod.int8),
        "seq_len": seq_len,
        "max_text_tokens": max_text_tokens,
        "raw_token_count": raw_token_count,
        "truncated": raw_token_count > max_text_tokens,
        "text_context": context.cpu().to(torch_mod.float32),
        "context_dim": int(context.shape[-1]),
    }
    return text_pack


def encode_video(vae, video_chw_t, device, vae_dtype, torch_mod):
    with torch_mod.no_grad():
        latent = vae.encode([video_chw_t.to(device=device, dtype=vae_dtype)])[0].detach().cpu()
    return {
        "video_latent": latent.to(torch_mod.float32),
        "latent_shape": list(latent.shape),
    }


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    setup_logging()

    dataset_root = Path(args.dataset_root)
    output_root = Path(args.output_root)
    weights_dir = Path(args.weights_dir)

    token = get_hf_token(args)

    if not args.skip_dataset_download:
        if not token:
            raise RuntimeError(
                "Missing Hugging Face token. Set HF_TOKEN or pass --hf-token to download "
                "the JiaMao/film dataset."
            )
        download_dataset(
            args.dataset_repo,
            dataset_root,
            token,
            max_workers=args.download_max_workers,
            retries=args.download_retries,
            retry_sleep=args.download_retry_sleep,
        )
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    if not args.skip_weights_download:
        download_weights(
            args.weights_repo,
            weights_dir,
            token,
            max_workers=args.download_max_workers,
            retries=args.download_retries,
            retry_sleep=args.download_retry_sleep,
        )

    t5_checkpoint, vae_checkpoint, tokenizer_dir = ensure_local_assets(args)

    # Import torch and Wan modules only after paths/checkpoints are ready.
    import torch

    if not torch.cuda.is_available():
        # Wan's T5 module defines a default arg with torch.cuda.current_device().
        # Patch it for CPU-only hosts before importing Wan modules.
        torch.cuda.current_device = lambda: torch.device("cpu")

    sys.path.insert(0, str(Path(args.wan_repo)))
    from wan.modules.t5 import T5EncoderModel
    from wan.modules.vae2_2 import Wan2_2_VAE

    device = select_device(torch, args.device)
    text_dtype = select_dtype(torch, args.text_dtype)
    vae_dtype = select_dtype(torch, args.vae_dtype)
    if device.type == "cpu":
        # Wan VAE/text encoder hit dtype mismatch on CPU with bf16; force fp32 for stability.
        if text_dtype != torch.float32 or vae_dtype != torch.float32:
            logging.info(
                "CPU runtime detected. Overriding dtypes to float32 for compatibility."
            )
        text_dtype = torch.float32
        vae_dtype = torch.float32

    logging.info("Using device=%s text_dtype=%s vae_dtype=%s", device, text_dtype, vae_dtype)
    logging.info("Initializing text encoder from %s", t5_checkpoint)
    text_encoder = T5EncoderModel(
        text_len=args.max_text_tokens,
        dtype=text_dtype,
        device=device,
        checkpoint_path=str(t5_checkpoint),
        tokenizer_path=str(tokenizer_dir),
    )

    logging.info("Initializing Wan2.2 video VAE from %s", vae_checkpoint)
    vae = Wan2_2_VAE(
        vae_pth=str(vae_checkpoint),
        dtype=vae_dtype,
        device=device,
    )

    pairs = collect_chunk_pairs(dataset_root)
    if not pairs:
        raise RuntimeError("No txt+mp4 chunk pairs found under dataset root.")

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.jsonl"
    run_meta_path = output_root / "run_metadata.json"

    summary = {
        "dataset_repo": args.dataset_repo,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "weights_repo": args.weights_repo,
        "weights_dir": str(weights_dir),
        "max_text_tokens": args.max_text_tokens,
        "target_fps": args.target_fps,
        "max_frames": args.max_frames,
        "spatial_multiple": args.spatial_multiple,
        "download_max_workers": args.download_max_workers,
        "download_retries": args.download_retries,
        "download_retry_sleep": args.download_retry_sleep,
        "device": str(device),
        "text_dtype": str(text_dtype),
        "vae_dtype": str(vae_dtype),
        "total_pairs": len(pairs),
    }
    write_json(run_meta_path, summary)

    processed = 0
    skipped = 0
    failed = 0
    max_raw_tokens = -1
    max_raw_tokens_key: Optional[str] = None
    truncated_count = 0

    for idx, pair in enumerate(pairs, start=1):
        rel_parent = pair.rel_stem.parent
        stem = pair.rel_stem.name
        out_dir = output_root / rel_parent

        text_vec_path = out_dir / f"{stem}.text_emb.pt"
        video_vec_path = out_dir / f"{stem}.video_emb.pt"
        meta_path = out_dir / f"{stem}.meta.json"

        if (
            not args.overwrite
            and text_vec_path.exists()
            and video_vec_path.exists()
            and meta_path.exists()
        ):
            skipped += 1
            continue

        try:
            out_dir.mkdir(parents=True, exist_ok=True)

            text = pair.txt_path.read_text(encoding="utf-8", errors="replace")
            text_pack = encode_text(
                text_encoder=text_encoder,
                text=text,
                device=device,
                max_text_tokens=args.max_text_tokens,
                torch_mod=torch,
            )
            raw_tokens = int(text_pack["raw_token_count"])
            if raw_tokens > max_raw_tokens:
                max_raw_tokens = raw_tokens
                max_raw_tokens_key = pair.key
            if text_pack["truncated"]:
                truncated_count += 1

            video_tensor, video_stats = read_video_tensor(
                mp4_path=pair.mp4_path,
                target_fps=args.target_fps,
                max_frames=args.max_frames,
                spatial_multiple=args.spatial_multiple,
                torch_mod=torch,
            )
            video_pack = encode_video(
                vae=vae,
                video_chw_t=video_tensor,
                device=device,
                vae_dtype=vae_dtype,
                torch_mod=torch,
            )

            torch.save(text_pack, text_vec_path)
            torch.save(video_pack, video_vec_path)

            pair_meta = {
                "key": pair.key,
                "txt": str(pair.txt_path),
                "mp4": str(pair.mp4_path),
                "text_vec": str(text_vec_path),
                "video_vec": str(video_vec_path),
                "raw_token_count": raw_tokens,
                "seq_len": int(text_pack["seq_len"]),
                "truncated": bool(text_pack["truncated"]),
                "video_latent_shape": video_pack["latent_shape"],
                "video_stats": video_stats,
            }
            write_json(meta_path, pair_meta)
            append_jsonl(manifest_path, pair_meta)

            processed += 1
            if idx % args.log_every == 0:
                logging.info(
                    "Progress %d/%d | processed=%d skipped=%d failed=%d",
                    idx,
                    len(pairs),
                    processed,
                    skipped,
                    failed,
                )

            del text_pack
            del video_tensor
            del video_pack
            gc.collect()

        except Exception as exc:
            failed += 1
            err = {
                "key": pair.key,
                "txt": str(pair.txt_path),
                "mp4": str(pair.mp4_path),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            append_jsonl(output_root / "failures.jsonl", err)
            logging.error("Failed key=%s error=%s", pair.key, exc)

    final_stats = {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "total_pairs": len(pairs),
        "max_raw_tokens": max_raw_tokens,
        "max_raw_tokens_key": max_raw_tokens_key,
        "truncated_count": truncated_count,
        "max_text_tokens": args.max_text_tokens,
        "coverage_ok": max_raw_tokens <= args.max_text_tokens if max_raw_tokens >= 0 else False,
    }
    write_json(output_root / "summary.json", final_stats)

    logging.info("Done. %s", json.dumps(final_stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
