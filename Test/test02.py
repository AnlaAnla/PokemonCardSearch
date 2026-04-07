from PIL import Image
import numpy as np

p1 = r"C:\Code\ML\Image\_TEST_DATA\Card_test\test05\945e0cc0884c8766a5883ea9593def9d.png"
p2 = r"C:\Code\ML\Image\_TEST_DATA\Card_test\test05\2_945e0cc0884c8766a5883ea9593def9d.jpg"

a = np.array(Image.open(p1).convert("RGB")).astype(np.int16)
b = np.array(Image.open(p2).convert("RGB")).astype(np.int16)

diff = np.abs(a - b)
print("mean diff =", diff.mean())
print("max diff =", diff.max())
print("changed ratio =", (diff > 0).any(axis=2).mean())