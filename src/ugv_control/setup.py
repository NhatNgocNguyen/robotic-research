from setuptools import find_packages, setup

package_name = 'ugv_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='SAC+ATT behavior-based cooperative navigation for UGVs',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'behavior_train_node = ugv_control.behavior_train_node:main',
            'behavior_controller = ugv_control.behavior_controller:main',
            'behavior_eval_node = ugv_control.behavior_eval_node:main',
        ],
    },
)
