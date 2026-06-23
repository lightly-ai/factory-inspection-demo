# Factory Visual Inspection with LightlyStudio + LightlyTrain

End-to-end defect detection pipeline on the NEU steel surface dataset — curate with LightlyStudio, auto-label with Gemini 2.5 Flash, train PicoDet-S with LightlyTrain.

## Contents

| File | Description |
|------|-------------|
| [`visual_inspection_factory.ipynb`](visual_inspection_factory.ipynb) | End-to-end notebook: download NEU dataset, curate in LightlyStudio, Gemini autolabeling, train PicoDet-S, evaluate |
| [`factory_video_script.md`](factory_video_script.md) | Video script for the screen-recording demo |

## Quickstart

```bash
pip install lightly-studio lightly-train kaggle google-genai supervision opencv-python
```

Set your API keys:
```bash
export GOOGLE_API_KEY=<your-gemini-key>   # Linux / macOS
$env:GOOGLE_API_KEY = "<your-gemini-key>"  # PowerShell
```

Get a [Kaggle API key](https://www.kaggle.com/docs/api), save to `~/.kaggle/kaggle.json`, then open `visual_inspection_factory.ipynb` and run all cells.

## What you get

- **Embedding-based curation** — 50 diverse images per class selected before spending any API budget
- **Gemini 2.5 Flash autolabeling** — bounding boxes on curated set only (~80% API cost reduction)
- **PicoDet-S training** — lightweight anchor-free detector ready for edge deployment
- **Per-sample evaluation** — push predictions back to LightlyStudio to find missed detections
- **COCO export** — compatible with any detection framework

## Requirements

- Python 3.10+
- GPU recommended
- [Kaggle API key](https://www.kaggle.com/docs/api) for dataset download
- [Google AI API key](https://aistudio.google.com/) for Gemini autolabeling

---

*Built by [Lightly AI](https://lightly.ai)*
