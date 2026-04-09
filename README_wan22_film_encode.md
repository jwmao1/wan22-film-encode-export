# Wan2.2 5B Film Encoding Pipeline

This pipeline downloads `JiaMao/film`, then encodes each chunk's `txt` and matching `mp4` into paired vectors for Wan2.2 5B fine-tuning.

## Files

- Pipeline script: `/home/efs/mjw29/wan22_film_encode_pipeline.py`
- tmux launcher: `/home/efs/mjw29/run_wan22_film_encode_tmux.sh`

## 1) Set Hugging Face token

```bash
export HF_TOKEN=hf_xxx
```

`JiaMao/film` appears to require authentication. Without token, download returns 401.

## 2) Start in tmux (background)

```bash
bash /home/efs/mjw29/run_wan22_film_encode_tmux.sh
```

## 3) Monitor progress

```bash
tail -f /home/efs/mjw29/wan22_film_encode.log
```

## 4) Output layout

- Dataset root: `/home/efs/mjw29/JiaMao/film`
- Vector root: `/home/efs/mjw29/JiaMao/film_wan22_5b_vectors`
- Folder structure under vector root mirrors dataset structure.
- For each chunk stem `xxx_chunk0001`:
  - `xxx_chunk0001.text_emb.pt`
  - `xxx_chunk0001.video_emb.pt`
  - `xxx_chunk0001.meta.json`

Global files:

- `manifest.jsonl`: one JSON line per successfully encoded chunk pair.
- `summary.json`: total processed/skipped/failed + max raw token stats + 2048 coverage check.
- `failures.jsonl`: per-sample error logs.
- `run_metadata.json`: run config snapshot.

## Text encoding format (`*.text_emb.pt`)

Saved dict keys:

- `input_ids` (int64, length 2048)
- `attention_mask` (int8, length 2048)
- `seq_len` (effective token length)
- `raw_token_count` (before truncation)
- `truncated` (bool)
- `max_text_tokens` (=2048)
- `text_context` (float32, shape `[seq_len, 4096]`)
- `context_dim` (=4096)

## Video encoding format (`*.video_emb.pt`)

Saved dict keys:

- `video_latent` (float32, VAE latent tensor)
- `latent_shape`

Video preprocessing:

- Sampled to target fps 24
- Max sampled frames 121
- Center-cropped to spatial multiples of 16
- Normalized to `[-1, 1]` before VAE encode

## Re-run with overwrite

```bash
export HF_TOKEN=hf_xxx
export CUDA_VISIBLE_DEVICES=''
/home/efs/cy/miniconda3/envs/wan/bin/python /home/efs/mjw29/wan22_film_encode_pipeline.py --overwrite --max-text-tokens 2048
```
