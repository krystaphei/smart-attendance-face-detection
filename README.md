# Smart Attendance with Face Detection

## Description 
A computer vision app that detects faces from a webcam, video, or iamge, gives each person a persistent ID as they move, and logs attendance with a timestamp to a CSV file.

It solves the problem of slow and error prone manual headcounting. The system counts the people visible  to the camera. It does not identify individuals, so it cannot verify enrollment or tell a student from a visitor. Name based attendance would need face recognition, which is outside the scope of the project.

## Setup
1. Install Python 3.9 or newer.
2. Install the dependencies: pip install -r requirements.txt

## How to run
Webcam: 
  python main.py

Recorded video: 
  python main.py --source samples/video1.mp4

Static image: 
  python main.py --source samples/photo1.jpg

Options: 
  --width 640     processing width
  --confirm 5     frames a face must be tracked before it is logged
  --log file.csv  attendance log file

Keys: q or ESC to quit, s to save a screenshot into screenshots/.

