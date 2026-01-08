from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'ugv_formation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Mission scenarios for UGV formation control',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'leader_sine = ugv_formation.mission_sine:main',
            'leader_waypoint = ugv_formation.mission_waypoint:main',
            'leader_mow = ugv_formation.mission_mow:main',
        ],
    },
)
