# wan22-film-encode-export

Minimal code bundle required to run `/home/efs/mjw29/README_wan22_film_encode.md`.

Included files:
- `README_wan22_film_encode.md`
- `wan22_film_encode_pipeline.py`
- `run_wan22_film_encode_tmux.sh`
- minimal `wan/` package subset required by the pipeline

Not included:
- Wan2.2 model weights
- tokenizer files
- Hugging Face dataset contents
- local conda environment

Required runtime dependencies:
- `numpy`
- `torch`
- `huggingface_hub`
- `decord`
- `transformers`
- `ftfy`
- `regex`
- `einops`
- `sentencepiece`
- `tmux` for the launcher script

Notes:
- `README_wan22_film_encode.md` is preserved as the original machine-local run note.
- The pipeline script still contains the original absolute default paths from `/home/efs/...`.
- To run this repo elsewhere, pass explicit arguments such as `--wan-repo`, `--weights-dir`, `--dataset-root`, and `--output-root`.
