import cv2

img = cv2.imread('photos/realmarid.jpg')
## วาดเส้นลงบนภาพ
cv2.line(img,(0,0),(150,300),(255,100,255),6)

cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()