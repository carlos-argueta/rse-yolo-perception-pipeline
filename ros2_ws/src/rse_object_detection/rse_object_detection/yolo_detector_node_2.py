#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

class YoloDetectorNode(Node):
    """
    A ROS 2 node that subscribes to an image topic, performs YOLO object detection,
    and publishes the annotated image for visualization in RVIZ.
    """
    def __init__(self):
        # Initialize the node
        super().__init__('yolo_detector_node_2')
        
        # --- Parameters ---
        model_name = 'yolo11n.pt'
        self.topic_in = '/zed2/zed/rgb/image_rect_color'
        self.topic_out = '/detections/image_annotated'
        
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
        
        # Create the publisher
        self.image_pub = self.create_publisher(Image, self.topic_out, 10)
        
        self.get_logger().info(f'Node initialized. Subscribing to {self.topic_in}. Publishing to {self.topic_out}.')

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

        # --- Publish the annotated image ---
        try:
            # Convert the annotated OpenCV image back to a ROS Image message
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8")
            # Copy the header from the input message to keep the timestamp sync
            annotated_msg.header = msg.header
            # Publish the message
            self.image_pub.publish(annotated_msg)
        except Exception as e:
            self.get_logger().error(f'Failed to convert and publish annotated image: {e}')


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

if __name__ == '__main__':
    main()