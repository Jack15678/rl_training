FROM nvcr.io/nvidia/isaac-lab:2.3.2

WORKDIR /workspace/rl_training

COPY . .

# ponytail: the base image owns Isaac Sim/Lab/RSL-RL versions; install extra
# project dependencies explicitly only if a non-RSL workflow needs them.
RUN /workspace/isaaclab/isaaclab.sh -p -m pip install \
    --no-cache-dir \
    --no-deps \
    -e /workspace/rl_training/source/rl_training

ENTRYPOINT ["/workspace/isaaclab/isaaclab.sh", "-p"]
CMD ["scripts/tools/list_envs.py"]
