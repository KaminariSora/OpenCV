import cv2

img = cv2.imread('photos/realmarid.jpg')
## ตีเส้นสี่เหลี่ยมลงบนภาพ
cv2.rectangle(img,(50,50),(150,300),(0,255,0),6)
cv2.rectangle(img,(1,2),(500,300),(0,255,0),6)

cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()