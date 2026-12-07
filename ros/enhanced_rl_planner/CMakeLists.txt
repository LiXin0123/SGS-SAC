cmake_minimum_required(VERSION 3.0.2)
project(enhanced_rl_planner)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS})

catkin_install_python(PROGRAMS
  scripts/enhanced_rl_planner.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY launch rviz scripts DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
