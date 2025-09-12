Badminton Shot Analysis Using Python

This Python script allows you to analyze a badminton shot from an image and classify it into one of four types:

Shot Types:

Smash – powerful downward shot

Clear – high and deep shot to the opponent’s backcourt

Drop – soft shot just over the net

Net – delicate shot close to the net

How It Works:

Image Input: The script asks you to enter the path of a badminton photo.

Preprocessing: The image is resized to 224x224 pixels and normalized to match the input format expected by the model.

Model Prediction:

Uses a ResNet18 convolutional neural network (CNN) backbone.

The network predicts probabilities for each shot type.

The shot with the highest probability is chosen as the predicted type.

Output: Displays the predicted shot type and the confidence score.

Requirements:

Python 3.9+

Libraries: torch, torchvision, Pillow

Install dependencies using:

pip install torch torchvision pillow

Usage:

Run the script:

python badminton_shot_analysis.py


Enter the path to your badminton photo when prompted:

Enter path of badminton photo: sample.jpg


See the result:

Predicted Shot: smash
Confidence: 0.87
