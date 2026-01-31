import mmap
import cv2
import numpy as np
import time
import signal
import sys

SHM_NAME = "YoloIPC_SharedMemory"
INPUT_WIDTH = 640
INPUT_HEIGHT = 640
CHANNELS = 3
IMAGE_SIZE = INPUT_WIDTH * INPUT_HEIGHT * CHANNELS
SHM_SIZE = IMAGE_SIZE + 1

running = True

def signal_handler(sig, frame):
    global running
    running = False

signal.signal(signal.SIGINT, signal_handler)

def main():
    global running
    
    try:
        print("Waiting for Producer...")
        while True:
            try:
                shm_map = mmap.mmap(-1, SHM_SIZE, tagname=SHM_NAME)
                break
            except:
                time.sleep(1)

        print("Consumer connected. Press 'q' to quit.")
        cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
        
        while running:
           
            while running and shm_map[0] != 1:
                time.sleep(0.001)
            
            if not running: break
            
            shm_map.seek(1)
            image_data = shm_map.read(IMAGE_SIZE)
            
            frame = np.frombuffer(image_data, dtype=np.uint8).reshape((INPUT_HEIGHT, INPUT_WIDTH, CHANNELS))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            shm_map.seek(0)
            shm_map.write(b'\x00')
            
            cv2.imshow("Output", frame_bgr)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        shm_map.close()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
