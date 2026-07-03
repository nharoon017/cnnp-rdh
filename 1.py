import cv2
import numpy as np

img = cv2.imread("input.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Resize
gray = cv2.resize(gray, (512, 512))

cross = np.zeros_like(gray)
dot = np.zeros_like(gray)

for i in range(512):
    for j in range(512):
        if (i + j) % 2 == 0:
            cross[i, j] = gray[i, j]
        else:
            dot[i, j] = gray[i, j]

cv2.imshow("Gray Image", gray)
cv2.imshow("Cross Set", cross)
cv2.imshow("Dot Set", dot)

cv2.imwrite("cross_set.png", cross)
cv2.imwrite("dot_set.png", dot)

cv2.waitKey(0)
cv2.destroyAllWindows()