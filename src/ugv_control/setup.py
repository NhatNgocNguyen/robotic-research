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
    description='MADDPG+RBF and PD controllers for UGV formation control',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pd_controller = ugv_control.pd_controller:main',
            'formation_controller = ugv_control.formation_controller:main',
            'training_node = ugv_control.training_node:main',
        ],
    },
)
