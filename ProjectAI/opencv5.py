import cv2
## ฟังชั้นแปลงสีเป็น gray
def conver_to_gray(img):
    return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
## ฟังชั้นปรับขนาดภาพ
def resize_img(img,w,h):
    return cv2.resize(img,(w,h))

def main():
    # อ่านภาพ
    img = cv2.imread('photos/realmarid.jpg')
    
    # แปลงเป็น gray
    gray = conver_to_gray(img)
    
    # ปรับขนาดภาพ
    resize = resize_img(gray,500,300)
    
    # show ภาพ
    cv2.imshow("image",resize)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


main()    
    