FROM nvcr.io/nvidia/isaac-lab:2.3.2

WORKDIR /workspace/rl_training

COPY . .

# ponytail: the base image owns Isaac Sim/Lab/RSL-RL versions; install extra
# project dependencies explicitly only if a non-RSL workflow needs them.
RUN /workspace/isaaclab/isaaclab.sh -p -m pip install \
    --no-cache-dir \
    --no-build-isolation \
    --no-deps \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    rsl-rl-lib==5.0.1 \
    -e /workspace/rl_training/source/rl_training

ENTRYPOINT ["/workspace/isaaclab/isaaclab.sh", "-p"]
CMD ["scripts/tools/list_envs.py"]
