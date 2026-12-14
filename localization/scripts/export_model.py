"""Export a trained model to TensorFlow Lite for on-device use (thesis 3.8.7 / Ch. 6).

    python scripts/export_model.py --run runs/final

Writes model.tflite next to model.keras. ONNX export (tf2onnx) is not wired up
because the thesis does not say which converter or opset the app used.
"""

import argparse
from pathlib import Path

import _common  # noqa: F401
import keras
import tensorflow as tf

from navimind_localization.models import hybrid  # noqa: F401  (custom layers)

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
a = ap.parse_args()
run = Path(a.run)
model = keras.models.load_model(run / "model.keras", compile=False)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
(run / "model.tflite").write_bytes(conv.convert())
print("wrote", run / "model.tflite")
