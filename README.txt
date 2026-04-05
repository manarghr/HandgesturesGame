=============================================================
  ROCK PAPER SCISSORS AI - Project Guide (Beginner Friendly)
=============================================================

What is this project?
----------------------
This project teaches a computer to recognize hand gestures (rock, paper,
scissors) using your webcam. It uses a neural network trained on real photos
of hands, then lets you play a live game against an AI opponent.

Key result: 98.33% accuracy on the test set using our custom dataset.


=============================================================
  PART 1: THE NOTEBOOK (game.ipynb) - How the AI is trained
=============================================================

--------------------------------------------------------------
STEP 1 - Install required libraries
--------------------------------------------------------------
  !pip install tensorflow scikit-learn matplotlib opencv-python

  What this does:
  - tensorflow  → the deep learning framework (builds and trains neural nets)
  - scikit-learn → tools for splitting data and measuring accuracy
  - matplotlib  → draws charts and graphs
  - opencv-python → reads images and works with your webcam

  IMPORTANT: If you have multiple Python versions installed, run the install
  from the exact Python the notebook uses. Check with:
      import sys; print(sys.executable)
  Then install using that path, e.g.:
      C:/Python312/python.exe -m pip install tensorflow ...


--------------------------------------------------------------
STEP 2 - Import libraries
--------------------------------------------------------------
  import tensorflow as tf, cv2, numpy as np, matplotlib, sklearn ...

  Think of imports like opening a toolbox. You grab only the tools you need
  before starting work.


--------------------------------------------------------------
STEP 3 - Load the dataset
--------------------------------------------------------------
  The dataset lives in: dataset/game data/
  Three folders: paper/, rock/, scissors/
  Each folder holds photos of that hand gesture.

  The code reads every image, resizes it to 64x64 pixels, and stores:
    - X = the image pixel values (the input to the AI)
    - y = the label (0=paper, 1=rock, 2=scissors)

  Why 64x64? Smaller images train faster. The model still learns the shapes
  of hands even at this resolution.


--------------------------------------------------------------
STEP 4 - Visualize sample images
--------------------------------------------------------------
  Shows a grid of random photos from the dataset using matplotlib.
  This is a sanity check — you want to make sure the images loaded correctly
  and the labels match what you see.


--------------------------------------------------------------
STEP 5 - Split into training and test sets
--------------------------------------------------------------
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

  80% of images are used to TRAIN the model.
  20% are kept aside to TEST it (the model never sees these during training).

  This is like studying for an exam with practice questions, then taking a
  real test with questions you've never seen before.

  Labels are also one-hot encoded:
    rock     → [0, 1, 0]
    paper    → [1, 0, 0]
    scissors → [0, 0, 1]
  This format is required for the neural network's output layer.


--------------------------------------------------------------
STEP 6 - Build the model (Transfer Learning with MobileNetV2)
--------------------------------------------------------------
  Instead of building a neural network from scratch, we use MobileNetV2 —
  a model already trained on millions of images by Google.

  We "freeze" its layers (so it doesn't change what it already knows), then
  add our own small layers on top to specialize it for rock/paper/scissors.

  This is called Transfer Learning. It's like hiring an expert photographer
  and teaching them your specific style — they already know the basics.

  Our added layers:
    GlobalAveragePooling2D → squashes the image features into a 1D list
    Dense(128, relu)       → learns patterns from those features
    Dropout(0.3)           → randomly turns off 30% of neurons to prevent
                             memorization (overfitting)
    Dense(3, softmax)      → outputs 3 probabilities (one per gesture class)

  The final output might look like: [0.02, 0.95, 0.03]
  That means: 2% paper, 95% rock, 3% scissors → predicted: ROCK


--------------------------------------------------------------
STEP 7 - Train the model
--------------------------------------------------------------
  model.fit(X_train, y_train, epochs=20, batch_size=32,
            validation_split=0.1, callbacks=[EarlyStopping])

  - epochs: how many times the model goes through all training data
  - batch_size: processes 32 images at a time (instead of all at once)
  - validation_split: uses 10% of training data to check progress
  - EarlyStopping: automatically stops if the model stops improving
                   (prevents wasting time or overfitting)

  During training you'll see accuracy go up and loss go down — that's good!


--------------------------------------------------------------
STEP 8 - Plot training results
--------------------------------------------------------------
  Two graphs are drawn:
    1. Accuracy over epochs (training vs validation)
    2. Loss over epochs (training vs validation)

  You want training and validation lines to stay close together.
  If training accuracy is high but validation is low → overfitting (bad).


--------------------------------------------------------------
STEP 9 - Evaluate the model
--------------------------------------------------------------
  model.evaluate(X_test, y_test)
  classification_report(y_test, y_pred)

  This tests the model on images it has NEVER seen.
  Our model achieved: 98.33% accuracy

  The classification report shows precision/recall per class, so you can
  see if the model struggles with any specific gesture.

  A confusion matrix is also shown as a heatmap — diagonal values should be
  high (correct predictions), off-diagonal should be near zero (mistakes).


--------------------------------------------------------------
STEP 10 - Save the model
--------------------------------------------------------------
  model.save("models/rps_robust_model.h5")

  Saves the trained model to a file so you don't have to retrain every time.
  The game.py file loads this saved model to make real-time predictions.


=============================================================
  PART 2: THE GAME (game.py) - Playing against the AI
=============================================================

How it works:
  1. Opens your webcam
  2. Draws a green box — put your hand inside it
  3. Every frame, it predicts your gesture using the trained model
  4. It averages the last 15 predictions to avoid jittery results
  5. Press SPACE to "play" that gesture vs the AI's random choice
  6. After 5 plays, a round-end screen shows the winner

Controls:
  SPACE  → play your current gesture
  Q      → quit

Round system:
  - Each round = 5 plays
  - Whoever wins more plays wins the round
  - Your overall round record is tracked across multiple rounds

Probability bars:
  Below the green box, 3 bars show how confident the model is:
    paper:   ██████░░░░  60%
    rock:    ░░░░░░░░░░   5%
    scissors:███████░░░  35%


=============================================================
  PART 3: CUSTOM DATASET vs KAGGLE DATASET
=============================================================

We tested two datasets:
  1. Kaggle dataset (downloaded from the internet)
  2. Our own dataset (photos we took ourselves)

Results:
  Kaggle dataset  → lower accuracy, more confusion between gestures
  Our dataset     → 98.33% accuracy, clean results

Why does our dataset perform better?

  - Same lighting conditions as the actual game environment
  - Same webcam/camera perspective as gameplay
  - Our hands, our angles, our backgrounds
  - No mismatch between training data and real-world usage

This is a classic machine learning principle:
  Your model performs best when training data matches real-world conditions.
  Stock datasets are convenient but often introduce a "domain gap."

Dataset breakdown (our custom photos):
  paper:    712 images
  rock:     726 images
  scissors: 750 images
  Total:    ~2,188 images


=============================================================
  FILE STRUCTURE
=============================================================

GameCV/
  game.py              → the live webcam game
  game.ipynb           → the training notebook
  paper.png            → gesture image overlaid on AI side
  rock.png
  scissors.png
  models/
    rps_robust_model.h5  → the saved trained model
  dataset/
    game data/
      paper/           → 712 training images
      rock/            → 726 training images
      scissors/        → 750 training images


=============================================================
  HOW TO RUN
=============================================================

1. Train the model (only needed once):
   Open game.ipynb in Jupyter and run all cells top to bottom.

2. Play the game:
   python game.py

   Make sure your webcam is connected and models/rps_robust_model.h5 exists.


=============================================================
  REQUIREMENTS
=============================================================

  Python 3.10-3.12 recommended (3.13 may have compatibility issues)

  pip install tensorflow scikit-learn matplotlib opencv-python

=============================================================
