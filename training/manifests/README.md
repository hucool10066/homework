# Fashionpedia main-27 1000-image test manifests

These files pin the held-out test set used by the garment-detection training branch.

## Source and selection

- Dataset: Fashionpedia (official validation split, 1158 labelled images).
- Test selection: random.Random(42).shuffle(sorted images by image id), then first 1000.
- Classes: Fashionpedia main apparel categories (original category IDs 0–26, 27 classes).
- Test size: 1000 images, 4038 bounding boxes, all 27 classes present.
- Official Fashionpedia test labels are not public; this is a held-out subset of the official validation split.

## Files

- `fashionpedia_main27_test1000.txt` — test image file names (one per line).
  - SHA-256: `9F65E13AECD691D0EFBB11BCA8F6E3AFAFB6560B1D50A2D9FBB13142860E9F9B`
- `fashionpedia_main27_test1000_coco.json` — COCO-format labels for the 1000 images.
  - SHA-256: `BCFEB35158641DC27D0A2634800ACDC50BF552C4A1FD7EBF7114BA876AF946BA`
- `fashionpedia_main27_classes.json` — YOLO id to original Fashionpedia category mapping.
  - SHA-256: `C53237B50887BDB139957063341FCFB26D36C86A5CF31F137702AC195477517F`

## Images and license

The 1000 test images are not stored in Git. They are extracted from the official
`val_test2020.zip` archive by `training/prepare_fashionpedia.py` into
`datasets/fashionpedia_yolo/images/test/`. The Fashionpedia annotations are
licensed under CC BY 4.0; images remain subject to the licenses of their
original sources (Flickr, Unsplash, Pexels, etc.). See the dataset page:
<https://fashionpedia.github.io/home/data_license.html>.
