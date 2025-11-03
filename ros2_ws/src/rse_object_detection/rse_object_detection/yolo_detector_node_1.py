#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

class YoloDetectorNode(Node):
    """
    A ROS 2 node that subscribes to an image topic, performs YOLO object detection,
    and displays the results in a window.
    """
    def __init__(self):
        # Initialize the node
        super().__init__('yolo_detector_node')
        
        # --- Parameters ---
        model_name = 'yolo11n.pt'
        self.topic_in = '/zed2/zed/rgb/image_rect_color'
        self.window_name = "YOLO Detections"

        # --- Initialization ---
        self.get_logger().info(f"Loading YOLO model: {model_name}...")
        try:
            self.model = YOLO(model_name)
            self.get_logger().info('YOLO model loaded successfully.')
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLO model: {e}')
            rclpy.shutdown()
            return

        # Initialize CV Bridge
        self.bridge = CvBridge()

        # Create the subscriber
        self.subscription = self.create_subscription(
            Image,
            self.topic_in,
            self.image_callback,
            10) # QoS profile depth
        
        self.get_logger().info(f'Node initialized, subscribing to {self.topic_in}')

    def image_callback(self, msg):
        """
        Callback function for the image subscriber.
        """
        self.get_logger().debug('Received image')
        try:
            # Convert ROS Image message to OpenCV image (BGR8 format)
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
            return

        # --- Perform YOLO detection ---
        results = self.model(cv_image, verbose=False)
        result = results[0] # Get the first result

        # --- Visualize the results ---
        annotated_frame = result.plot()

        # Display the image in a window
        cv2.imshow(self.window_name, annotated_frame)
        cv2.waitKey(1) # Required to refresh the imshow window

def main(args=None):
    rclpy.init(args=args)

    yolo_detector_node = YoloDetectorNode()
    
    try:
        rclpy.spin(yolo_detector_node)
    except KeyboardInterrupt:
        yolo_detector_node.get_logger().info('Keyboard interrupt, shutting down...')
    finally:
        # Clean up
        yolo_detector_node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()