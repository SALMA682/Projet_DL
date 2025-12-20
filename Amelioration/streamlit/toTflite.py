import tensorflow as tf

# Load Keras model
model = tf.keras.models.load_model("C:/Users/PC/Desktop/Lab_DL/ighirouaiour_venv/Amelioration/streamlit/model/pneumonia_classifier.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save file
with open("pneumonia_model.tflite", "wb") as f:
    f.write(tflite_model)

print("Done: pneumonia_model.tflite generated!")
