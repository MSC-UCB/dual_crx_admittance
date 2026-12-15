"""Start the admittance node (and optionally its GUI) next to a running dual_crx_control launch.

    ros2 launch dual_crx_admittance admittance.launch.py
    ros2 launch dual_crx_admittance admittance.launch.py active_arms:="[left]" gui:=false record:=true
    ros2 launch dual_crx_admittance admittance.launch.py law:=joint

The control launch must run with method:=ruckig (default), input_rate_hz:=125.0 (not its
default) and the collision limiter on. Arms start disabled; enable from the GUI or with
    ros2 service call /crx5ia/admittance/left/enable std_srvs/srv/SetBool "{data: true}"
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare('dual_crx_admittance'), 'config', 'admittance.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('active_arms', default_value='[left, right]',
                              description='Arms to control, e.g. "[left]"'),
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('record', default_value='false', choices=['true', 'false'],
                              description="Write runs/<time>_admittance/admittance.csv"),
        DeclareLaunchArgument('law', default_value='cartesian', choices=['cartesian', 'joint'],
                              description='Admittance law of both arms (fixed until restart)'),
        Node(package='dual_crx_admittance', executable='admittance_node.py', name='admittance',
             namespace='crx5ia', output='screen',
             parameters=[config, {
                 'active_arms': ParameterValue(LaunchConfiguration('active_arms')),
                 'record': ParameterValue(LaunchConfiguration('record'), value_type=bool),
                 'left.law': LaunchConfiguration('law'),
                 'right.law': LaunchConfiguration('law')}]),
        Node(package='dual_crx_admittance', executable='admittance_gui.py', name='admittance_gui',
             namespace='crx5ia', output='screen', condition=IfCondition(LaunchConfiguration('gui'))),
    ])
