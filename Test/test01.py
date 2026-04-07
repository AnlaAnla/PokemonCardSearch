import cv2
from PIL import Image, ImageOps


img_path = r"C:\Code\ML\Image\_TEST_DATA\Card_test\test05\13ac199c298d487cf409bb7219129f671770373414520.jpg"
img = Image.open(img_path).convert('RGB')
img = ImageOps.exif_transpose(img)

save_path = r"C:\Code\ML\Image\_TEST_DATA\Card_test\test05\2_13ac199c298d487cf409bb7219129f671770373414520.jpg"
img.save(save_path)
print('end')