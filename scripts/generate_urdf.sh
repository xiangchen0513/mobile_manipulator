#!/usr/bin/env bash
set -eo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# ROS setup scripts may reference unset variables: enable nounset after sourcing.
source /opt/ros/humble/setup.bash
source /home/xiangchen/ws_ros2/CarNavSim/install/setup.bash
set -u
mkdir -p "$PROJECT_DIR/generated"
ENTRY="$PROJECT_DIR/description/car_with_xarm.urdf.xacro"
SUFFIX=""
CHECK_ARGS=()
XACRO_ARGS=()
if [[ "${1:-}" == "--v02" ]]; then
    shift
    SUFFIX="_v02"
    CHECK_ARGS=(--v02)
    XACRO_ARGS=(simulation_v02:=true)
fi
# Version selection belongs to --v02, preventing v0.2 data in v0.1 filenames.
for ARG in "$@"; do
    if [[ "$ARG" == simulation_v02:=* ]]; then
        echo 'Use --v02 to select the simulation model.' >&2
        exit 2
    fi
done
/usr/bin/python3 /opt/ros/humble/bin/xacro --deps "$ENTRY" "${XACRO_ARGS[@]}" "$@" > "$PROJECT_DIR/generated/xacro_dependencies${SUFFIX}.txt"
/usr/bin/python3 /opt/ros/humble/bin/xacro "$ENTRY" "${XACRO_ARGS[@]}" "$@" -o "$PROJECT_DIR/generated/mobile_manipulator${SUFFIX}.urdf"
test -s "$PROJECT_DIR/generated/mobile_manipulator${SUFFIX}.urdf"
/usr/bin/python3 "$PROJECT_DIR/scripts/check_urdf.py" "${CHECK_ARGS[@]}"
if command -v check_urdf >/dev/null 2>&1; then
    check_urdf "$PROJECT_DIR/generated/mobile_manipulator${SUFFIX}.urdf" > "$PROJECT_DIR/generated/check_urdf${SUFFIX}.log" 2>&1
    cat "$PROJECT_DIR/generated/check_urdf${SUFFIX}.log"
else
    echo 'check_urdf not installed; Python tree/resource checks passed.'
fi
