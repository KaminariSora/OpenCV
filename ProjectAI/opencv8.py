import cv2

img = cv2.imread('photos/realmarid.jpg')
## วาดวงกลมแบบระบายสี
cv2.circle(img,(100,100),100,(0,0,255),thickness=-1)
## วาดวงกลมแบบไม่ระบายสี
cv2.circle(img,(300,300),100,(0,0,255),thickness=10)
cv2.imshow('image',img)
cv2.waitKey(0)
cv2.destroyAllWindows()