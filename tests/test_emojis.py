import cv2
import numpy as np
import os

# Path to emoji folder
base_path = os.path.join("..", "assets", "emojis")
emotions = ["happy", "sad", "angry", "fear", "neutral", "surprised"]

# Dummy frame to simulate webcam (480x640, white background)
frame = np.ones((480, 640, 3), dtype=np.uint8) * 255

for e in emotions:
    path = os.path.join(base_path, f"{e}.png")
    emoji_img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if emoji_img is None:
        print(f"Could not load {path}")
        continue

    # Handle transparency: replace alpha with white background
    if emoji_img.shape[2] == 4:
        alpha = emoji_img[:, :, 3] / 255.0
        for c in range(3):
            emoji_img[:, :, c] = alpha * emoji_img[:, :, c] + (1 - alpha) * 255
        emoji_img = emoji_img[:, :, :3]

    # Resize emoji for display
    emoji_resized = cv2.resize(emoji_img, (100, 100))

    # Place emoji next to frame (right side)
    combined = np.hstack((frame, np.ones((frame.shape[0], 120, 3), dtype=np.uint8) * 255))
    combined[10:110, frame.shape[1]+10:frame.shape[1]+110] = emoji_resized

    cv2.imshow(f"Emoji Preview: {e}", combined)
    cv2.waitKey(1000)  # Show each emoji for 1 second

cv2.destroyAllWindows()
