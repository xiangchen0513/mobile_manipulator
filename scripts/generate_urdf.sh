#!/usr/bin/env bash
set -eo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# ROS setup scripts may reference unset variables: enable nounset after sourcing.
source /opt/ros/humble/setup.bash
source /home/xiangchen/ws_ros2/CarNavSim/install/setup.bash
set -u
mkdir -p "$PROJECT_DIR/generated"
ENTRY="$PROJECT_DIR/description/car_with_xarm.urdf.xacro"
/usr/bin/python3 /opt/ros/humble/bin/xacro --deps "$ENTRY" "$@" > "$PROJECT_DIR/generated/xacro_dependencies.txt"
/usr/bin/python3 /opt/ros/humble/bin/xacro "$ENTRY" "$@" -o "$PROJECT_DIR/generated/mobile_manipulator.urdf"
test -s "$PROJECT_DIR/generated/mobile_manipulator.urdf"
/usr/bin/python3 "$PROJECT_DIR/scripts/check_urdf.py"
if command -v check_urdf >/dev/null 2>&1; then
    check_urdf "$PROJECT_DIR/generated/mobile_manipulator.urdf" > "$PROJECT_DIR/generated/check_urdf.log" 2>&1
    cat "$PROJECT_DIR/generated/check_urdf.log"
else
    echo 'check_urdf not installed; Python tree/resource checks passed.'
fi
