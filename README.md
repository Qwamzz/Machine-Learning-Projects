# Machine Learning Projects

Hands-on machine learning projects covering classification, audio and natural
language processing. Each one goes from raw data through feature engineering
and training to an evaluated model.

| Project | Task | Approach | Result |
|---|---|---|---|
| [Spoken Digit Classifier](Digit-audio-classifier) | Recognise spoken digits 0 to 9 from audio | MFCC features with `librosa`, Random Forest, Flask web app and live microphone prediction | About **98%** test accuracy |
| [Heart Disease Prediction](Heart%20Disease%20Prediction) | Predict heart disease from clinical measurements | Exploratory analysis, one-hot encoding and scaling, logistic regression | **86.8%** test accuracy |
| [Named Entity Recognition](Named_Entity_Recognition_%28NER%29) | Tag people, places, organisations and other entities in text | Word and tag indexing, padded sequences, BiLSTM network in Keras | Sequence tagging model |

## Project highlights

### Spoken Digit Classifier

Trained on the [Free Spoken Digit Dataset](https://huggingface.co/datasets/mteb/free-spoken-digit-dataset).
The code is split into modules for feature extraction, training and prediction.
You can predict from the command line, upload a WAV file through the Flask web
app, or speak into the microphone for a real-time prediction.

### Heart Disease Prediction

I explored the 303-patient UCI heart disease dataset to see which features
separate the two classes, such as chest pain type, maximum heart rate and
exercise-induced angina. A logistic regression model then reached 86.8% on the
held-out 30%, almost the same as its training accuracy, so it isn't overfitting.

### Named Entity Recognition

Built on a labelled NER corpus. I map words and tags to indices, pad the
sentences to a fixed length and train a bidirectional LSTM that predicts one
tag per word.

## Tech stack

Python, NumPy, pandas, scikit-learn, TensorFlow/Keras, librosa, Matplotlib,
seaborn and Flask.

## Running the projects

The notebooks were written in Google Colab. Each notebook has an
**Open in Colab** badge, or you can run it locally with Jupyter. The digit
classifier is a regular Python project:

```bash
git clone https://github.com/Qwamzz/Machine-Learning-Projects.git
cd Machine-Learning-Projects/Digit-audio-classifier
pip install -r requirements.txt
python src/train.py
python web/app.py
```
