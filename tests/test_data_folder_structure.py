import os

emotions = ['happy', 'sad', 'angry', 'surprise', 'fear', 'neutral']

for folder in ['train', 'val']:
    for emotion in emotions:
        base_path = os.path.join("..", "data")
        path = os.path.join(base_path, folder, emotion)
        print(f"../data/{folder}/{emotion}: {len(os.listdir(path))} images")
