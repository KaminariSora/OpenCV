import cv2

img = cv2.imread('photos/realmarid.jpg')
## พิมพ์ข้อความบนภาพ
cv2.putText(img,'Real Marid',(10,50),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),2)

cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()