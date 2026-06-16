import cv2
## แปลงสีรูปภาพ
img = cv2.imread('photos/realmarid.jpg')
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow('Real Madrid',gray)
cv2.waitKey()
cv2.destroyAllWindows()
