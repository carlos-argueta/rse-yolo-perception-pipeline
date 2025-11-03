#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray

class DetectionCounterNode(Node):
    """
    A simple downstream node that subscribes to raw detections,
    counts them by class, and prints a summary.
    """
    def __init__(self):
        # Initialize the node with the new name
        super().__init__('detection_counter_node')
        
        # --- Parameters ---
        self.topic_in = '/detections/raw'
        self.print_frequency_hz = 1.0  # How often to print (in Hz)

        # --- Internal Data ---
        self.detection_counts = {}

        # Create the subscriber
        self.subscription = self.create_subscription(
            Detection2DArray,
            self.topic_in,
            self.detection_callback,
            10)
        
        # Create a timer to print the results periodically
        self.print_timer = self.create_timer(
            1.0 / self.print_frequency_hz,
            self.print_summary)
        
        self.get_logger().info(f'Detection counter node initialized.')
        self.get_logger().info(f'Subscribing to: {self.topic_in}')

    def detection_callback(self, msg: Detection2DArray):
        """
        Callback function for the detection subscriber.
        This is where we update our counts.
        """
        # Loop through every detection in the received array
        for detection in msg.detections:
            # Each detection can have multiple hypotheses (results)
            # We'll just take the first one, which is standard
            if not detection.results:
                continue

            # Get the class name and score
            result = detection.results[0]
            class_id = result.hypothesis.class_id
            
            # --- This is the core logic ---
            self.detection_counts[class_id] = self.detection_counts.get(class_id, 0) + 1

    def print_summary(self):
        """
        Timer callback to print the formatted summary.
        """
        if not self.detection_counts:
            self.get_logger().info('--- No Detections Received Yet ---')
            return

        self.get_logger().info('---======= DETECTION TOTALS =======---')
        
        # Sort the dictionary by class name for a stable, readable list
        sorted_items = sorted(self.detection_counts.items())
        
        for class_name, count in sorted_items:
            # Use padding to make the output line up nicely
            self.get_logger().info(f'  -> {class_name:<15}: {count}')
        
        self.get_logger().info('--------------------------------------')


def main(args=None):
    rclpy.init(args=args)
    
    counter_node = DetectionCounterNode()
    
    try:
        rclpy.spin(counter_node)
    except KeyboardInterrupt:
        pass
    finally:
        counter_node.get_logger().info('Shutting down detection counter.')
        counter_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()