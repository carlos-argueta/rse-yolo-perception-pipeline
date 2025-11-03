#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose, BoundingBox2D, Pose2D, Point2D

class YoloDetectorNode(Node):
    """
    A ROS 2 node that subscribes to an image topic, performs YOLO object detection,
    and publishes BOTH an annotated image and the raw detection data.
    """
    def __init__(self):
        # Initialize the node
        super().__init__('yolo_detector_node_3') 
        
        # --- Parameters ---
        model_name = 'yolo11n.pt'
        self.topic_in = '/zed2/zed/rgb/image_rect_color'
        self.topic_out_image = '/detections/image_annotated'
        self.topic_out_detections = '/detections/raw'

        # --- Initialization ---
        self.get_logger().info(f"Loading YOLO model: {model_name}...")
        try:
            self.model = YOLO(model_name)
            # Store class names
            self.class_names = self.model.names
            self.get_logger().info(f'YOLO model loaded. Class names: {self.class_names}')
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
        
        # Create the publisher for the annotated image
        self.image_pub = self.create_publisher(Image, self.topic_out_image, 10)
        
        # Create the publisher for raw detections
        self.detections_pub = self.create_publisher(Detection2DArray, self.topic_out_detections, 10)
        
        self.get_logger().info(f'Node initialized. Subscribing to {self.topic_in}.')
        self.get_logger().info(f'Publishing annotated image to {self.topic_out_image}.')
        self.get_logger().info(f'Publishing raw detections to {self.topic_out_detections}.')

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

        # --- 1. Publish Annotated Image ---
        annotated_frame = result.plot()
        try:
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated_frame, "bgr8")
            annotated_msg.header = msg.header # Sync timestamp
            self.image_pub.publish(annotated_msg)
        except Exception as e:
            self.get_logger().error(f'Failed to publish annotated image: {e}')

        # --- 2. Publish Raw Detections ---
        detections_array = Detection2DArray()
        detections_array.header = msg.header # Sync timestamp

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # (N, 4) in xyxy format
            confs = result.boxes.conf.cpu().numpy()  # (N,)
            classes = result.boxes.cls.cpu().numpy() # (N,)

            for i in range(len(boxes)):
                xmin, ymin, xmax, ymax = boxes[i]
                
                # Create Detection2D message
                detection = Detection2D()
                detection.header = msg.header # Sync timestamp

                # Bounding Box
                bbox = BoundingBox2D()
                
                # Use Point2D for center
                center_point = Point2D()
                center_point.x = (xmin + xmax) / 2.0
                center_point.y = (ymin + ymax) / 2.0
                
                bbox.center.position = center_point # Pose2D has a Point2D 'position'
                bbox.size_x = float(xmax - xmin)
                bbox.size_y = float(ymax - ymin)
                
                detection.bbox = bbox

                # Object Hypothesis (Class and Score)
                obj_hyp = ObjectHypothesisWithPose()
                obj_hyp.hypothesis.class_id = self.class_names[int(classes[i])]
                obj_hyp.hypothesis.score = float(confs[i])
                detection.results.append(obj_hyp)

                # Add to the array
                detections_array.detections.append(detection)

        # Publish the complete array
        self.detections_pub.publish(detections_array)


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