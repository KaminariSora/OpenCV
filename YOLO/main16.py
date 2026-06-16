from ultralytics import YOLO,solutions
import cv2
from function.helper import extract_detections,create_mask
import numpy as np
"""
{0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}
"""
def detect_from_video(video_path,confiden=0.5,device='cuda'):
    cap = cv2.VideoCapture(video_path)
    model = YOLO('model/yolo11n.pt').to(device)
    cv2.namedWindow("YOLOV11 DETECT FROM VIDEO",cv2.WINDOW_NORMAL)
    ## ตั่งค่าเริ่มต้น
    left_points =   np.array([[69, 400], [623, 414]])
    right_point= np.array([[654, 465], [1275, 438]])
    
    left_line= solutions.ObjectCounter(
        reg_pts=left_points,
        names = model.names,
        draw_tracks=False,
        line_thickness=2,
        view_in_counts=False,
        view_out_counts=False,
    )
    
    right_line= solutions.ObjectCounter(
        reg_pts=right_point,
        names = model.names,
        draw_tracks=False,
        line_thickness=2,
        view_in_counts=False,
        view_out_counts=False,
    )
    
    
    
    while cap.isOpened():
        success,frame = cap.read()
        if not success:
            print(" video error ")
            break 
    
        ## start track
        track = model.track(frame,persist=True,show=False,verbose=False,conf=confiden)
        
        left_line.start_counting(frame,track)
        right_line.start_counting(frame,track)
        
        
        result_data = extract_detections(track,model)
        for values in result_data:
            clsname = values['classname']
            cx,cy = values['center']
            x1,y1,x2,y2 = values['box']

            if clsname == "car":
                
                cv2.circle(frame,(cx,cy),2,(255,0,255),5)
               # cv2.line(img,(10,10),(cx,cy),(0,255,0),2)
          
       
        cv2.putText(frame,f"LEFT = {len(left_line.count_ids)} RIGHT = {len(right_line.count_ids)}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.imshow('YOLOV11 DETECT FROM VIDEO',frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    
    
detect_from_video('video/car.mp4',0.3)    

