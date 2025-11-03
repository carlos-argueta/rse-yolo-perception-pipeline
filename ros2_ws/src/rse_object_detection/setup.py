from setuptools import find_packages, setup

import os
from glob import glob

package_name = 'rse_object_detection'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name), glob('rviz/*.rviz')),
        (os.path.join('share', package_name), glob('urdf/*.*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='carlos',
    maintainer_email='c.argueta@s1s2.ai',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolo_detector_node_1 = rse_object_detection.yolo_detector_node_1:main',
            'yolo_detector_node_2 = rse_object_detection.yolo_detector_node_2:main',
            'yolo_detector_node_3 = rse_object_detection.yolo_detector_node_3:main',
            'detection_counter_node = rse_object_detection.detection_counter_node:main', 
        ],
    },
)
