import cv2
##อ่านและแสดงผลภาพ jpg
img = cv2.imread('photos/realmarid.jpg')
cv2.imshow('PHOTO', img)
cv2.waitKey()
cv2.destroyAllWindows()
