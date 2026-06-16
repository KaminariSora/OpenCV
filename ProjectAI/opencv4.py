import cv2
## resize ภาพ
img = cv2.imread('photos/realmarid.jpg')

resize = cv2.resize(img,(500,250))

cv2.imshow('photo',resize)
cv2.waitKey(0)
cv2.destroyAllWindows()