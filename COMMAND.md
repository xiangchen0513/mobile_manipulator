conda activate env_isaaclab
  cd /home/xiangchen/isaac/projects/mobile_manipulator

  python scripts/load_mobile_manipulator.py --v02-sim



如果想在 GUI 中运行正式 C1 姿态保持测试，运行：

  python scripts/check_static_stability.py \
    --mode C1 \
    --collisionfix \
    --steps 1500