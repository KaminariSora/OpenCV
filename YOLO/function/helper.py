
from ultralytics import YOLO
import cv2
import numpy as np
def extract_detections(results,model):
    detections = []
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy() ## box
        scores = result.boxes.conf.cpu().numpy() ## conf
        classed = result.boxes.cls.cpu().numpy() ## classed
        for box,score,cls in zip(boxes,scores,classed):
            label = f"{model.names[int(cls)]}:{score:.2f}" ##ใช้สำหรับ puttext
            clsname = model.names[int(cls)] ##.ใช้สำหรับ if else by classed
            x1,y1,x2,y2 = map(int,box) ## ใช้สำหรับวาดสี่เหลียม
            cx,cy = (x1+x2) // 2 , (y1+y2) // 2
            detections.append({
                "box":(x1,y1,x2,y2),
                "score":score,
                "classid":cls,
                "label":label,
                "classname":clsname,
                "center":(cx,cy)
            })
    return detections        
        
        
def create_mask(frame,reg):
    mask = np.zeros_like(frame)
    cv2.fillPoly(mask,[reg],(255,255,255))   
    return cv2.bitwise_and(frame,mask)    
        
            
       