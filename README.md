<p align="center">
  <img src="assets/EEG-JEPA-framework.png" width="100%" alt="EEG-JEPA framework">
</p>

<h1 align="center">EEG-JEPA</h1>

<p align="center">
  <strong>Structured Latent Prediction for EEG Foundation Models</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.00114"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2608.00114-b31b1b.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB">
  <img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C">
</p>

Official implementation of **EEG-JEPA: Structured Latent Prediction for EEG
Foundation Models**. EEG-JEPA predicts contextual EMA representations at
structured electrode-time targets instead of reconstructing masked waveforms.
It combines N-MET target support with hierarchical supervision at L3, L6, L9,
and the final encoder layer.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer is recommended.

## Training and fine-tuning

The release includes one-command entry points for the complete workflow:

```bash
bash scripts/preprocess_stage1.sh
bash scripts/pretrain_stage1.sh
bash scripts/preprocess_stage2.sh
bash scripts/pretrain_stage2.sh
bash scripts/finetune.sh
```

Required paths and GPU settings are supplied through environment variables.
See [`docs/TRAINING.md`](docs/TRAINING.md) for commands and
[`docs/DATA_FORMATS.md`](docs/DATA_FORMATS.md) for data layouts.

## Fork research plan · 本地研究入口

[Start here · EEG-JEPA 表征研究与实验交接](research/README.md) — [实验协议](research/PROTOCOL.md) · [配置草案](research/plan.json) · [报告模板](research/REPORT.md)

Fork-only proposal for encoder diagnostics, SADL adaptation and multi-scale transfer. No training results are claimed. The upstream training defaults are unchanged.

## Documentation

- [Training and fine-tuning](docs/TRAINING.md)
- [Data formats](docs/DATA_FORMATS.md)
- [Paper-to-code method map](docs/METHOD_MAP.md)
- [Representation analysis](analysis/README.md)

## Tests

```bash
python -m pytest -q
```

## Citation

If this repository supports your work, please cite our
[paper](https://arxiv.org/abs/2608.00114):

```bibtex
@misc{li2026eegjepastructuredlatentprediction,
      title={EEG-JEPA: Structured Latent Prediction for EEG Foundation Models},
      author={Jinhao Li and Zhiyuan Ma and Xueqiao Han and Zhongye Xia and Xinche Zhang and Shanghong Xie and Yixuan Liu and Yongjian Li and Runmin Gan and Tianlin Huo and Sen Song},
      year={2026},
      eprint={2608.00114},
      archivePrefix={arXiv},
      primaryClass={eess.SP},
      url={https://arxiv.org/abs/2608.00114}
}
```

## Acknowledgment

The tokenizer, encoder, and downstream protocol build on
[CBraMod](https://github.com/wjq-learning/CBraMod). See [`NOTICE`](NOTICE) for
attribution.
