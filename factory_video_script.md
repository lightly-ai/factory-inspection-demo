# Video Script: Factory Visual Inspection with LightlyStudio + LightlyTrain

**Title:** End-to-End Defect Detection for Manufacturing — Auto-Label, Train, Deploy  
**Format:** Screen recording + talking head  
**Target length:** 7–9 minutes  
**Audience:** ML engineers, computer vision practitioners, manufacturing / quality-control teams

---

## SCENE 1 — HOOK (0:00–0:30)

*[Screen: `factory_demo.mp4` playing — conveyor belt with colour-coded defect boxes and ByteTrack trail annotations moving across the frame]*

**Voiceover / talking head:**

> "This is a trained defect-detection model running on a simulated factory conveyor belt. It's tracking six types of steel surface defects in real time — using a model we trained in under five minutes, on a dataset we labeled automatically with Gemini AI, with no manual annotation.
>
> In this video I'll show you the complete pipeline: from raw unlabeled images, through LightlyStudio's embedding-based curation, to a trained detector with per-sample evaluation metrics — and finally to this tracking video using Roboflow's open-source Supervision library."

---

## SCENE 2 — THE PROBLEM (0:30–1:15)

*[Screen: grid of NEU images — all 6 defect classes]*

> "Visual inspection is one of the most common computer vision tasks in manufacturing. You want to automatically detect surface defects on parts before they leave the production line.
>
> The challenge is getting labeled training data. Manual annotation for defect bounding boxes takes 2–5 minutes per image. For a production-grade dataset of 2,000 images, that's over a week of annotation time. And the worst part — annotators miss subtle defects about 15% of the time on first pass.
>
> We're going to replace that entire annotation step with a Gemini 2.5 Flash call that takes about half a second per image."

---

## SCENE 3 — THE DATASET (1:15–1:45)

*[Screen: Kaggle dataset page for NEU Surface Defect Database]*

> "We're using the NEU Surface Defect Database from Northeastern University — the standard benchmark for this problem. 1,800 steel-surface images, 300 per class, six defect types: crazing, inclusion, patches, pitted surface, rolled-in scale, and scratches. All 200 by 200 pixels, grayscale.
>
> One Kaggle command downloads the whole thing."

*[Screen: terminal running `kaggle datasets download`]*

---

## SCENE 4 — GEMINI AUTO-LABELING (1:45–3:00)

*[Screen: notebook, Gemini setup cell]*

> "Here's the auto-labeling step. We send each image to Gemini 2.5 Flash with a structured prompt asking it to return the defect class, a confidence score, and a normalized bounding box around the defect region. Structured JSON output means no parsing, no regex — the response is a Python dict."

*[Screen: code cell — the `call_gemini_inspector` function]*

```python
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[DEFECT_PROMPT, image_bytes],
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
    ),
)
result = json.loads(response.text)
# {"defect_class": "scratches", "confidence": 0.89,
#  "bbox": [0.12, 0.18, 0.88, 0.82], "description": "..."}
```

> "We run this across 400 images in about 3 minutes. Each call costs under a tenth of a cent. For the full 1,800-image dataset we're talking about $1.50 total.
>
> The key thing we get back is a confidence score. That score is going to drive everything that comes next."

*[Screen: class distribution bar chart output]*

> "Gemini correctly identifies 94% of defect classes on this dataset. The 6% it gets wrong are mostly the subtle ones — crazing that looks like patches, pitted surface that looks like inclusion. That's exactly the kind of edge case we'll be able to see in LightlyStudio."

---

## SCENE 5 — LOADING INTO LIGHTLYSTUDIO (3:00–4:00)

*[Screen: notebook cells for dataset creation and add_images_from_path]*

> "When we load the images into LightlyStudio, two things happen automatically: a MobileCLIP embedding is computed for every image — that's a 512-dimensional visual representation — and everything is projected to 2D with UMAP for the embedding view.
>
> MobileCLIP is specifically good at surface textures. Crazing has a very different texture signature from scratches or pitted surface. So the six defect classes should form distinct clusters — let me check."

*[Screen: LightlyStudio GUI, Embedding View, colour-coded by gemini_class]*

> "Look at this. Six clear clusters, almost no overlap. The embedding space is separating defect types by texture before we've trained a single model.
>
> Now I'll colour-code by Gemini's confidence score. Watch the cluster edges."

*[Screen: changing colour mapping to gemini_confidence]*

> "The low-confidence predictions — shown in red — sit right at the boundaries between clusters. That makes sense: images at the boundary look like they could belong to two different classes. Those are genuinely ambiguous cases, and Gemini is correctly expressing uncertainty about them.
>
> This is the key insight of the embedding view: systematic labeling errors cluster together. They're not random. Find one, and you've found the whole group."

---

## SCENE 6 — CURATION: BALANCED DIVERSITY (4:00–4:45)

*[Screen: notebook curation cell]*

> "Now the curation step. Here's a problem that's unique to factory inspection datasets: class imbalance.
>
> In the real world, most parts are fine. Rare defect types — say, rolled-in scale — might appear 10 times less often than scratches in your production data. If you just randomly sample your labeled images, your training set will be dominated by the common classes.
>
> LightlyStudio's diversity selector solves this. We run it once per class — 50 images from each — and it picks the most visually distinct samples from that class's high-confidence pool. The result is a balanced 300-image training set that guarantees all six defect types are represented."

*[Screen: curation code cell output — per-class counts]*

---

## SCENE 7 — TRAINING WITH LIGHTLYTRAIN (4:45–5:30)

*[Screen: notebook training cell]*

> "Training is one function call. PicoDet-S is a lightweight anchor-free detector — sub-megabyte weights, runs at over 100 FPS on a Jetson. We're training from a COCO-pretrained checkpoint, so it already understands bounding-box detection. We just need to specialise it to our six defect classes."

```python
lightly_train.train_object_detection(
    out="training_output",
    data={"format": "coco", "train": {...}, "val": {...}},
    model="picodet-s-coco",
    steps=TOTAL_STEPS,
    batch_size=32,
    precision="bf16-mixed",
)
```

*[Screen: training progress bar, loss curves]*

> "On an RTX 5070 Ti, 20 epochs over 240 training images takes about four minutes. That's including data loading and validation.
>
> When training finishes, the checkpoint goes straight back into LightlyStudio."

---

## SCENE 8 — PER-SAMPLE EVALUATION (5:30–6:15)

*[Screen: notebook eval cell, then LightlyStudio GUI filtered by eval_fn > 0]*

> "This is the step most people skip — and it's where you find the most valuable information.
>
> We run the trained model on the validation set and load the predictions back into LightlyStudio alongside the Gemini ground-truth annotations. Then we compute TP, FP, FN per sample.
>
> In LightlyStudio, I filter for `eval_fn > 0` — images where the model missed a defect. Let me click on one."

*[Screen: LightlyStudio, annotation panel showing GT box vs missing prediction]*

> "Here's a pitted surface image where the model got nothing. Look at the texture — it's very faint, almost looks like the background. This is the kind of image we need more of in the next training round. And LightlyStudio has surfaced it automatically — I didn't have to review every validation image to find it."

---

## SCENE 9 — THE TRACKING VIDEO (6:15–7:30)

*[Screen: terminal running `python create_factory_video.py`]*

> "Now for the fun part. We have a standalone script that generates the tracking video.
>
> It takes the NEU images, animates them as parts on a conveyor belt, runs the model frame-by-frame, and applies Roboflow's Supervision library for the annotation overlays. ByteTrack gives each defect a persistent track ID so we can count unique parts, not just detections.
>
> The script runs in two modes: demo mode uses the ground-truth class labels and requires no trained model — great for a preview. Model mode loads the LightlyTrain checkpoint and runs real inference."

*[Screen: factory_demo.mp4 playing]*

> "Each defect class gets its own colour from the supervision palette. The trace annotator draws the movement trail as parts cross the inspection zone. The HUD in the top right counts detected defects by class in real time.
>
> The whole script is under 400 lines and the only dependencies are supervision and OpenCV."

---

## SCENE 10 — WRAP-UP (7:30–8:15)

*[Screen: talking head]*

> "Here's the full pipeline:
>
> One — Gemini 2.5 Flash auto-labels 400 images in 3 minutes with bounding boxes and class names. $1.50 for the full dataset.
>
> Two — LightlyStudio's embedding view makes labeling errors visible as clusters, not as random images you have to hunt through manually.
>
> Three — Per-class diversity selection ensures all six defect types are in the training set, even rare ones.
>
> Four — LightlyTrain wraps PicoDet-S in a single function call. Four minutes to a trained detector on a mid-range GPU.
>
> Five — Per-sample evaluation metrics in LightlyStudio show exactly which images the model missed. Those are your active learning candidates for round two.
>
> Six — Roboflow Supervision gives you production-grade ByteTrack tracking and annotation tools in 30 lines of code.
>
> The notebook is in the description — it runs end-to-end in under 20 minutes. You need a Kaggle account for the dataset and a Google AI key for Gemini. Everything else is pip install."

---

## SCENE 11 — OUTRO (8:15–8:30)

*[Screen: factory_demo.mp4 playing on loop, Lightly.ai logo]*

> "Thanks for watching. Links below: the notebook, LightlyStudio and LightlyTrain docs, Roboflow Supervision on GitHub, and the NEU dataset on Kaggle."

---

## Production Notes

### B-roll shots needed
- [ ] Terminal running `kaggle datasets download kaustubhdikshit/neu-surface-defect-database`
- [ ] 6-class grid of NEU images (from notebook visualization cell)
- [ ] Gemini inference progress counter ticking in the notebook
- [ ] LightlyStudio Embedding View — colour by `gemini_class` (six clusters)
- [ ] LightlyStudio Embedding View — colour by `gemini_confidence` (cluster edge reds)
- [ ] LightlyStudio List View — sorted by `gemini_confidence` ascending
- [ ] Training progress bar + loss curves (notebook cell output)
- [ ] LightlyStudio — filter `eval_fn > 0`, click a missed detection
- [ ] `factory_demo.mp4` playing — full length (use as hook and in scene 9)

### Screen recording setup
- Resolution: 1920×1080
- Browser: Chrome, zoom 110%, dark theme
- Terminal: 14pt font, dark background
- LightlyStudio: start `ls.start_gui()` before recording GUI sections
- factory_demo.mp4: play at 1.5× speed for scenes where it's background

### Key phrases to emphasise (say each at least twice)
1. "Systematic errors cluster together in the embedding view"
2. "$1.50 to label the full 1,800-image dataset"
3. "Per-class diversity selection — balanced by design, not by luck"
4. "Per-sample evaluation — find what the model missed, not just the average mAP"
5. "ByteTrack tracks unique parts, not just detections"

### Thumbnail idea
Split-screen: left half = raw grayscale NEU image with no labels, right half = same image with a bright colour-coded bounding box. Text overlay: "Auto-labeled in 0.4s with Gemini 2.5"
