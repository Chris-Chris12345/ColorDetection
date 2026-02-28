import cv2
import numpy as np

capture = cv2.VideoCapture(0)

while True:
    ret, frame = capture.read()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) 
    '''H → Hue (color)
    S → Saturation (intensity)
    V → Value (brightness)'''

    #creating a mask
    lower_red = np.array([0,120,70])
    upper_red = np.array([10,255,255])

    lower_red2 = np.array([170,120,70])
    upper_red2 = np.array([180,255,255])

    mask1 = cv2.inRange(hsv,lower_red, upper_red)
    mask2 = cv2.inRange(hsv,lower_red2,upper_red2)
    mask = mask1 + mask2
    mask = cv2.GaussianBlur(mask,(5,5),0)

    #finding contours
    contours,_ = cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    for i in contours:
        area = cv2.contourArea(i)
        if area > 300:
            x,y,w,h = cv2.boundingRect(i)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,255),3)

            cv2.putText(frame, "Red color detected", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Color Detection", frame)
    cv2.imshow("Mask",mask)

    key = cv2.waitKey(1)
    if key == 27:
        break
capture.release()
cv2.destroyAllWindows()
