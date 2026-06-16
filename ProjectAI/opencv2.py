import cv2
##save รูป
img = cv2.imread('photos/realmarid.jpg')
cv2.imwrite('photos/newimage.jpg',img)
print("image savad")