import cv2
import numpy as np

capture = cv2.VideoCapture(1)

while True:
    ret, frame = capture.read()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) 
    '''H → Hue (color)
    S → Saturation (intensity)
    V → Value (brightness)'''

    #creating a mask
    lower_red = np.array([0,120,70])
    upper_red = np.array([10,255,255])

    mask = cv2.inRange(hsv,lower_red, upper_red)
    mask = cv2.GaussianBlur(mask,(5,5),0)

    #finding contours
    contours,_ = cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    for i in contours:
        area = cv2.contourArea(i)
        if area > 300:
            x,y,w,h = cv2.boundingRect(i)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,255),3)

    cv2.imshow("Color Detection", frame)
    cv2.imshow("Mask",mask)

    key = cv2.waitKey(1)
    if key == 27:
        break
capture.release()
cv2.destroyAllWindows()