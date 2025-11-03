#!/usr/bin/env python3
import cv2
from ultralytics import YOLO

class YoloProcessor:
    """
    A simple class that loads a video file, 
    performs YOLO object detection, and displays the results in a window.
    
    """
    def __init__(self):
        # --- Parameters ---
        model_name = 'yolo11n.pt'
        self.video_path = 'dash1.mp4'
        self.window_name = "YOLO Detections"

        # --- Initialization ---
        print(f"Loading YOLO model: {model_name}...")
        try:
            self.model = YOLO(model_name)
            print('YOLO model loaded successfully.')
        except Exception as e:
            print(f'Failed to load YOLO model: {e}')
            return

        
        # Open a video file
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            print(f"Error: Could not open video file {self.video_path}")
            return
            
        print(f'Video file loaded. Starting processing loop...')

    def run_loop(self):
        
        while self.cap.isOpened():
        
            ret, cv_image = self.cap.read()
            if not ret:
                print("End of video reached.")
                break
                
            # --- Perform YOLO detection ---
            results = self.model(cv_image, verbose=False)

            # Get the first result
            result = results[0]

            # --- Visualize the results ---
            annotated_frame = result.plot()

            # Display the image in a window
            cv2.imshow(self.window_name, annotated_frame)
            
            # Check for 'q' key to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("'q' key pressed, stopping.")
                break

    def cleanup(self):
        """
        Cleans up resources.
        """
        self.cap.release()
        cv2.destroyAllWindows()
        print("Video capture released and windows closed.")


def main():
    
    processor = YoloProcessor()
    
    try:
        processor.run_loop()
    except KeyboardInterrupt:
        print('Keyboard interrupt, shutting down...')
    finally:
        processor.cleanup()

if __name__ == '__main__':
    main()