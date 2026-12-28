# EmoStory: Emotion-Aware Story Generation
> [Jingyuan Yang](https://jingyuanyy.github.io/), Rucong Chen, Weibin Luo, [Hui Huang](https://vcc.tech/~huihuang)<sup>*</sup>  
> Shenzhen University<br>
> Emotion-aware Story Generation aims to generate subject-consistent visual stories with explicit emotional directions. This task is challenging due to the abstract nature of emotions, which must be grounded in concrete visual elements and consistently expressed across a narrative through visual composition.

<a href="https://arxiv.org/abs/2603.10349"><img src="https://img.shields.io/badge/arXiv-2603.10349-b31b1b.svg" height=22.5></a>

<p align="left">
<img src="docs/teaser.jpg" width="2373" alt=""/>  
<br>
Fig 1. Emotion-aware story generation with EmoStory, which introduces emotions (top: positive, bottom: negative) to given subjects (middle: neutral), generating coherent and emotionally expressive visual stories.
</p>


## Evaluation Dataset

The complete EmoStory evaluation dataset contains 600 story scripts in JSON format, with 75 stories for each of eight emotions. Each emotion covers 25 subjects with three stories per subject.

[Download the evaluation dataset (ZIP)](https://github.com/Chanshang/EmoStory/raw/refs/heads/main/dataset/2025_12_17_04_35_07_Agent_true_25items.zip). After extracting the archive, each story is stored as `<emotion>/<subject>/<scenario>/Story_Script.json` within the extracted folder.

## Quick Start

### Requirements

```bash
# 1) Clone the repository
git clone https://github.com/JingyuanYY/EmoStory.git
cd EmoStory

# 2) Create and activate env
conda create -n emostory python=3.12
conda activate emostory

# 3) Install the compatible torch version
# https://pytorch.org/get-started/previous-versions/
# CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 4) Install dependencies
pip install -r requirements.txt
```

> Tip: It is recommended to manually install the larger library by referring to the `req_without_dependence.txt` file, and follow the debug reminder for installation during runtime.

> You can download the baseline models Flux.1-dev from [here](https://huggingface.co/black-forest-labs/FLUX.1-dev) 

---

## EmoStory
<p align="left">
<img src="docs/method.jpg" width="3457" alt=""/>  
<br>
Fig 2. Overview of EmoStory. Agent-based story planning maps abstract emotions to concrete emotional prompts at semantic level, while region-aware story generation preserves subject consistency and enhances emotional expressiveness at pixel level.
</p>

### 1. Agent-based Story Planning

Configure the LLM API interface in `/ask_gpt/Coordinated_Agent.py`, then run the script.

```bash
python ask_gpt/Coordinated_Agent.py
```

Generated story script for eight emotion are written to `/results`.  
We have set up a sample: `/results/EmoStory_Script`

### 2. Region-aware Story Generation

EmoStory has a memory requirement, which can run in parallel on two 24GB GPUs. In the `bash.run.sh`, you can modify the `GPU-PAIRS` to specify GPU usage, and modify `STORY_DIR` to select the script position in `results`.

```bash
bash bash_run.sh
```

Generated story images for eight emotion are written to `/results`.  

---

## Results
### Qualitative Results

<p align="left">
<img src="docs/sota.png" width="698" alt=""/>  
<br>
Fig 3. Comparisons with state-of-the-art methods. EmoStory is superior in both emotion evocation and story expressiveness.
</p>

### Quantitative Results
<p align="left">
<img src="docs/sota_plot.jpg" width="4471" alt=""/>  
<br>
Fig 4. EmoStory (red) outperforms all compared methods (blue) and ablations (green) across three evaluation metrics.
</p>

## Emotion Evaluation (EmoAcc)

EmoAcc extracts projected image features with CLIP ViT-L/14, feeds them into a trained linear classifier, and applies softmax. The class order is `amusement`, `awe`, `contentment`, `excitement`, `anger`, `disgust`, `fear`, and `sadness`. The [evaluation script](evaluation/emoacc/emo_acc.py) loads the bundled [classifier weights](evaluation/emoacc/model_6.pth).

The story score is the mean probability assigned to the story's target emotion across its generated frames. For example, for a story targeting awe, read `mean_probabilities["awe"]` from the JSON output. The score ranges from 0 to 1 and reflects the classifier's estimate for the target class.

### Set up the evaluator

Use the Quick Start environment or install the evaluation dependencies in a Python 3.10+ environment.

```bash
python -m pip install "torch==2.6.0" "transformers==4.55.0" Pillow
```

Download the [CLIP ViT-L/14 backbone](https://huggingface.co/openai/clip-vit-large-patch14) from the repository root.

```bash
hf download openai/clip-vit-large-patch14 \
  config.json merges.txt model.safetensors preprocessor_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json \
  --local-dir models/clip-vit-large-patch14
```

### Score generated frames

```bash
python evaluation/emoacc/emo_acc.py \
  --image path/to/frame_01.png \
  --image path/to/frame_02.png \
  --device auto
```

Repeat `--image` for each generated frame in the story. The output contains per-frame distributions under `images` and their unweighted mean under `mean_probabilities`. Use `--clip-model` for an existing local CLIP directory, `--checkpoint` for a different classifier checkpoint, or `--device cpu` to run without a GPU.

## Citation
If you find this work useful, please kindly cite our paper:
```
@misc{yang2026emostoryemotionawarestorygeneration,
      title={EmoStory: Emotion-Aware Story Generation}, 
      author={Jingyuan Yang and Rucong Chen and Hui Huang},
      year={2026},
      eprint={2603.10349},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.10349}, 
}
```