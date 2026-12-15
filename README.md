# BanglaLRS

This repository contains the code, configuration files, and metadata required to reproduce the Bengali audiovisual speech recognition pipeline used in **BanglaLRS**, while excluding large raw media files, generated outputs, and model checkpoints.

Each component has its own dependencies. Install the corresponding `requirements.txt` files and use separate virtual environments to avoid dependency conflicts.

> **Update (15/12/2026):** The dataset split details are now available [here](https://drive.google.com/drive/folders/18I1-PcO9r92UFMHimA6vqkGcuYayhcf1).

<p align="center">
  <img src="pipeline.png" alt="BanglaLRS pipeline" width="100%">
</p>

## Pretrained Model

The trained BanglaLRS-Base checkpoint is available on Hugging Face: [reyazul/BanglaLRS-Base](https://huggingface.co/reyazul/BanglaLRS-Base). You can use it to run decoding directly without training.

```bash
pip install -U huggingface_hub

cd auto_avsr
hf download reyazul/BanglaLRS-Base last-v1.ckpt bn_tokens.json --local-dir exp_bn

python bn_decode.py \
  --ckpt exp_bn/last-v1.ckpt \
  --manifest data/splits/test.jsonl \
  --token-list exp_bn/bn_tokens.json \
  --beam-size 20
```

Input videos still need to go through steps 1 and 2 below (transcription, mouth ROI generation, and splits) so that the manifest points to valid ROI files.

## Folder Layout

- `banglavsr-data/`: video extraction and transcript generation
- `banglavsr-asr/`: transcript filtering, mouth ROI generation, dataset split creation, and token preparation
- `auto_avsr/`: Bengali visual speech recognition training and decoding, based on the [Auto-AVSR](https://github.com/mpc001/auto_avsr) codebase and environment (please clone the original repo for the necessary modules)

## Execution Order

### 1. Extraction and Transcription

```bash
cd banglavsr-data

bash setup.sh
source .venv-extract/bin/activate

python run.py \
  --url "https://www.youtube.com/watch?v=XXXX" \
  --out data \
  --limit 1

python transcribe.py \
  --clips /home/tigerit/Documents/banglavsr-data/data/clips \
  --out /home/tigerit/Documents/banglavsr-data/data/transcripts_bn.jsonl
```

### 2. Transcript Processing, ROI Generation, and Splits

```bash
cd banglavsr-asr

python data_prep.py \
  --transcripts /home/Documents/banglavsr-data/data/transcripts_bn.jsonl \
  --out_manifest m.jsonl \
  --out_vocab vocab.json

python build_roi.py \
  --manifest m.jsonl \
  --clips_dir /home/Documents/banglavsr-data/data/clips \
  --roi_dir data/roi \
  --mean_face ./20words_mean_face.npy \
  --out_manifest m_roi.jsonl

python split.py \
  --manifest m_roi.jsonl \
  --clips_dir /home/Documents/banglavsr-data/data/clips \
  --out_dir data/splits \
  --threshold 0.5
```

### 3. Model Training and Decoding

Set up the `auto_avsr` environment following the instructions in the upstream [Auto-AVSR repository](https://github.com/mpc001/auto_avsr), then run:

```bash
cd auto_avsr

python bn_train.py \
  --train-file data/splits/train.jsonl \
  --val-file data/splits/val.jsonl \
  --token-list bn_tokens.json \
  --pretrained-model-path vsr_trlrs3_base.pth \
  --freeze-encoder \
  --max-frames 800 \
  --precision bf16-mixed

python bn_decode.py \
  --ckpt exp_bn/last-v1.ckpt \
  --manifest data/splits/val.jsonl \
  --token-list bn_tokens.json \
  --beam-size 20 \
  --limit 20
```

## Notes

- Large media files and generated output directories are intentionally excluded from this repository. The trained checkpoint is hosted separately on [Hugging Face](https://huggingface.co/reyazul/BanglaLRS-Base).
- This repository is provided as a **reproducible code bundle**, rather than a complete archive of the BanglaLRS dataset.
- Paths shown above correspond to the original development environment and may need to be adjusted for a local installation.

## Citation

If you use BanglaLRS or this code, please cite:

```bibtex
@inproceedings{hasan2027banglalrs,
  title     = {BanglaLRS: A Continuous, Open-Vocabulary Benchmark for Bangla Visual Speech Recognition},
  author    = {Hasan, Kazi Reyazul and Haider, Chowdhury Mohammad Rakin and Islam, A. B. M. Alim Al},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Contact

If you face any issues running the code or need access to the contents, feel free to reach out at [kazireyazulhasan@gmail.com](mailto:kazireyazulhasan@gmail.com).
