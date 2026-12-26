# Face Mask Detection

An image classifier that decides whether a person is wearing a face mask, built to learn transfer learning with MobileNetV2.

![Sample images from the two classes](sample_images.png)

*Sample images from the dataset.*

## How it works

- **Data:** 7,553 images in two classes, 3,725 with a mask and 3,828 without.
- **Model:** MobileNetV2 pre-trained on ImageNet, with a new classification head for two classes.
- **Training:** images are resized to 224x224, varied with rotation, zoom, shift and flip, and 20% are kept for validation.
- **Output:** one number. Above 0.5 means without mask, below means with mask.

## A bug worth mentioning

The first version showed the labels the wrong way round. Keras gives class numbers in alphabetical order of the folder names, so `with_mask` became 0 and `without_mask` became 1. The prediction scripts were corrected. `quick_eval.py` still prints the old order, so use `test_model.py` to check results.

## Run it

```bash
git clone https://github.com/syrtm/face-mask-detection.git
cd face-mask-detection
pip install -r requirements.txt

python test_model.py               # try the trained model on sample images
python visualize_predictions.py    # draw a grid of predictions
python quick_train.py              # train again
```

The trained model is in `models/face_mask_detector.h5`. The dataset is part of the repository, so cloning takes a while (about 170 MB).

Webcam detection (`python main.py detect`) also needs OpenCV's face detector files, `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel`, in the `models/` folder. They are not included.

## Limits

I have not published a verified accuracy figure, because the results were not saved with the code. It is a learning project and has not been tested outside this dataset.

## Stack

Python, TensorFlow / Keras, OpenCV, scikit-learn.

---

Built by [Selay Yırtımcı](https://syrtm.github.io)
