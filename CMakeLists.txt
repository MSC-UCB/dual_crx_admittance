cmake_minimum_required(VERSION 3.8)
project(dual_crx_admittance)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

install(PROGRAMS
  scripts/admittance_node.py
  scripts/admittance_gui.py
  scripts/admittance_sim.py
  scripts/admittance_sim_joint.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  set(_env ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST OPENBLAS_NUM_THREADS=1
      PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/dual_crx_matplotlib)
  ament_add_pytest_test(frames test/test_frames.py TIMEOUT 30 ENV ${_env})
  ament_add_pytest_test(law test/test_law.py TIMEOUT 60 ENV ${_env})
  ament_add_pytest_test(reference test/test_reference.py TIMEOUT 30 ENV ${_env})
  ament_add_pytest_test(cycle_clock test/test_cycle_clock.py TIMEOUT 30 ENV ${_env})
  ament_add_pytest_test(arm test/test_arm.py TIMEOUT 120 ENV ${_env})
  ament_add_pytest_test(sim test/test_sim.py TIMEOUT 120 ENV ${_env})
  ament_add_pytest_test(node test/test_node.py TIMEOUT 120 ENV ${_env})
  ament_add_pytest_test(node_mock test/test_node_mock.py TIMEOUT 240 ENV ${_env})
  ament_add_pytest_test(gui test/test_gui.py TIMEOUT 60 ENV ${_env})
endif()

ament_package()
