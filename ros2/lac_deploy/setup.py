from setuptools import find_packages, setup

package_name = 'lac_deploy'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='LAC Authors',
    maintainer_email='liuyang.tohoku@gmail.com',
    description='LAC sim2sim deployment stack for the Unitree G1 (23 and 29 DOF).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'inference = lac_deploy.inference:main',
            'relay = lac_deploy.relay:main',
            'stiffness_control = lac_deploy.stiffness_control:main',
        ],
    },
)
