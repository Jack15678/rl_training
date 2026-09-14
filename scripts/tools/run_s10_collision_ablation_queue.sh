#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_ROOT="/workspace/rl_training"
QUEUE_ROOT="${ROOT}/logs/s10_collision_ablation_queue"
STATUS="${QUEUE_ROOT}/queue_status.tsv"
LOCK="${QUEUE_ROOT}/queue.lock"
EXPERIMENT_ROOT="${ROOT}/logs/rsl_rl/deeprobotics_s10_collision_ablation"
RACING_ROOT="/home/ubuntu/goai26-s10-racing"
RACING_IMAGE="s10-racing:dev"
RACING_BUILD_VOLUME="s10-racing-build"
mkdir -p "${QUEUE_ROOT}"

exec 9>"${LOCK}"
if ! flock -n 9; then
    printf '%s\n' "another S10 collision-ablation queue holds ${LOCK}" >&2
    exit 2
fi

if [[ ! -f "${STATUS}" ]]; then
    printf 'time\tbranch\tstage\tqueue_pid\tcontainer\tcontainer_id\tstarted\tended\texit_code\tcheckpoint\teval_result\tdetail\n' >"${STATUS}"
fi

branches=(
    m499-direct-open-seed42
    m499-reflex-open-seed42
    m499-reflex-closed-seed42
    m0-direct-open-seed42
    m0-reflex-open-seed42
    m0-reflex-closed-seed42
)
initializers=(m499 m499 m499 m0 m0 m0)
stage1_tasks=(
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    DiscreteObstacle-Open-57D-Deeprobotics-S10-v0
    DiscreteObstacle-Closed-57D-Deeprobotics-S10-v0
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    DiscreteObstacle-Open-57D-Deeprobotics-S10-v0
    DiscreteObstacle-Closed-57D-Deeprobotics-S10-v0
)
stage2_tasks=(
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    UnevenStairs-Closed-57D-Deeprobotics-S10-v0
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    UnevenStairs-Open-57D-Deeprobotics-S10-v0
    UnevenStairs-Closed-57D-Deeprobotics-S10-v0
)

now() { date --iso-8601=seconds; }

status() {
    local timestamp
    timestamp=$(now)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${timestamp}" "$1" "$2" "$$" "${3:-}" "${4:-}" "${5:-}" "${6:-}" "${7:-}" \
        "${8:-}" "${9:-}" "${10:-}" >>"${STATUS}"
    printf '[%s] branch=%s stage=%s queue_pid=%s container=%s exit_code=%s checkpoint=%s eval=%s detail=%s\n' \
        "${timestamp}" "$1" "$2" "$$" "${3:-}" "${7:-}" "${8:-}" "${9:-}" "${10:-}"
}

system_error() {
    local log=$1
    grep -Eiq 'CUDA.*(device lost|unknown error)|out of memory|No space left on device|ModuleNotFoundError|failed to import|cannot import name' "${log}"
}

run_compose() {
    local branch=$1 stage=$2 container=$3 log=$4
    shift 4
    local started client_pid container_id="" rc ended
    if docker inspect "${container}" >/dev/null 2>&1; then
        if [[ "$(docker inspect -f '{{.State.Running}}' "${container}")" == true ]]; then
            queue_stop="owned container ${container} is already running; refusing parallel work"
            status "${branch}" "${stage}:system_stop" "${container}" "" "" "" 75 "" "" "${queue_stop}"
            printf '%s\n' "${queue_stop}" >"${QUEUE_ROOT}/SYSTEM_STOP"
            aggregate
            exit 75
        fi
        docker rm "${container}" >/dev/null
    fi
    started=$(now)
    (
        cd "${ROOT}" || exit 125
        docker compose run --rm --name "${container}" rl "$@"
    ) >"${log}" 2>&1 &
    client_pid=$!
    for _ in {1..60}; do
        container_id=$(docker inspect -f '{{.Id}}' "${container}" 2>/dev/null || true)
        [[ -n "${container_id}" ]] && break
        kill -0 "${client_pid}" 2>/dev/null || break
        sleep 1
    done
    status "${branch}" "${stage}:running" "${container}" "${container_id}" "${started}" "" "" "" "" "client_pid=${client_pid}"
    wait "${client_pid}"
    rc=$?
    if (( rc == 0 )) && grep -Eq 'Error executing job|Traceback \(most recent call last\)|There was an error running python' "${log}"; then
        rc=1
    fi
    ended=$(now)
    status "${branch}" "${stage}:finished" "${container}" "${container_id}" "${started}" "${ended}" "${rc}" "" "" ""
    return "${rc}"
}

latest_run() {
    local suffix=$1
    find "${EXPERIMENT_ROOT}" -mindepth 1 -maxdepth 1 -type d -name "*_${suffix}" -printf '%T@\t%p\n' \
        | sort -n | tail -n 1 | cut -f2-
}

aggregate() {
    python3 "${ROOT}/scripts/tools/aggregate_s10_collision_ablation.py" "${QUEUE_ROOT}" \
        --doc "${ROOT}/docs/archive/preliminary_20260820/s10_collision_reflex_ablation.md" >>"${QUEUE_ROOT}/aggregate.log" 2>&1 || true
}

queue_stop=""
for index in "${!branches[@]}"; do
    branch=${branches[$index]}
    initializer=${initializers[$index]}
    stage1_task=${stage1_tasks[$index]}
    stage2_task=${stage2_tasks[$index]}
    branch_dir="${QUEUE_ROOT}/${branch}"
    mkdir -p "${branch_dir}"
    if [[ -f "${branch_dir}/SUCCESS" ]]; then
        status "${branch}" skipped "" "" "" "" 0 "" "" "success marker exists"
        continue
    fi

    available_kb=$(df -Pk / | awk 'NR==2 {print $4}')
    if (( available_kb < 10485760 )); then
        queue_stop="disk below 10 GiB before ${branch}"
        status "${branch}" system_stop "" "" "" "" 1 "" "" "${queue_stop}"
        break
    fi

    if [[ "${initializer}" == m499 ]]; then
        actor="${CONTAINER_ROOT}/pretrained/s10/s10_stairs_stable_up_57d_model499.onnx"
    else
        actor="${CONTAINER_ROOT}/pretrained/s10/policy.onnx"
    fi
    stage1_container="s10-ab-${branch%-seed42}-s1"
    run_compose "${branch}" stage1 "${stage1_container}" "${branch_dir}/stage1.log" \
        scripts/reinforcement_learning/rsl_rl/train.py --headless --task "${stage1_task}" --num_envs 4096 \
        --seed 42 --max_iterations 400 --run_name "${branch}-stage1" --actor_onnx "${actor}"
    rc=$?
    if (( rc != 0 )); then
        printf 'stage1 rc=%s\n' "${rc}" >"${branch_dir}/FAILED"
        if system_error "${branch_dir}/stage1.log"; then
            queue_stop="systemic stage1 failure in ${branch}"
            status "${branch}" system_stop "${stage1_container}" "" "" "" "${rc}" "" "" "${queue_stop}"
            break
        fi
        aggregate
        continue
    fi
    stage1_run=$(latest_run "${branch}-stage1")
    stage1_checkpoint="${stage1_run}/model_399.pt"
    if [[ -z "${stage1_run}" || ! -f "${stage1_checkpoint}" ]]; then
        printf '%s\n' "stage1 model_399.pt missing" >"${branch_dir}/FAILED"
        status "${branch}" stage1_checkpoint "" "" "" "" 1 "${stage1_checkpoint}" "" "missing fixed final checkpoint"
        aggregate
        continue
    fi
    stage1_actor="${branch_dir}/stage1_model399_actor.onnx"
    stage1_checkpoint_container="${stage1_checkpoint/#${ROOT}/${CONTAINER_ROOT}}"
    stage1_actor_container="${stage1_actor/#${ROOT}/${CONTAINER_ROOT}}"
    run_compose "${branch}" export_stage1 "s10-ab-${branch%-seed42}-export" "${branch_dir}/export.log" \
        scripts/tools/export_onnx_fast.py --checkpoint_path "${stage1_checkpoint_container}" --robot s10 \
        --output_path "${stage1_actor_container}"
    rc=$?
    if (( rc != 0 )); then
        printf '%s\n' "stage1 actor export failed" >"${branch_dir}/FAILED"
        aggregate
        continue
    fi

    stage2_container="s10-ab-${branch%-seed42}-s2"
    run_compose "${branch}" stage2 "${stage2_container}" "${branch_dir}/stage2.log" \
        scripts/reinforcement_learning/rsl_rl/train.py --headless --task "${stage2_task}" --num_envs 4096 \
        --seed 42 --max_iterations 600 --run_name "${branch}-stage2" --actor_onnx "${stage1_actor_container}"
    rc=$?
    if (( rc != 0 )); then
        printf 'stage2 rc=%s\n' "${rc}" >"${branch_dir}/FAILED"
        if system_error "${branch_dir}/stage2.log"; then
            queue_stop="systemic stage2 failure in ${branch}"
            status "${branch}" system_stop "${stage2_container}" "" "" "" "${rc}" "" "" "${queue_stop}"
            break
        fi
        aggregate
        continue
    fi
    stage2_run=$(latest_run "${branch}-stage2")
    final_checkpoint="${stage2_run}/model_599.pt"
    if [[ -z "${stage2_run}" || ! -f "${final_checkpoint}" ]]; then
        printf '%s\n' "stage2 model_599.pt missing" >"${branch_dir}/FAILED"
        aggregate
        continue
    fi
    printf '%s\n' "${final_checkpoint}" >"${branch_dir}/final_checkpoint.txt"
    final_checkpoint_container="${final_checkpoint/#${ROOT}/${CONTAINER_ROOT}}"
    final_actor="${branch_dir}/final_model599_actor.onnx"
    final_actor_container="${final_actor/#${ROOT}/${CONTAINER_ROOT}}"
    run_compose "${branch}" export_final "s10-ab-${branch%-seed42}-final-export" "${branch_dir}/final_export.log" \
        scripts/tools/export_onnx_fast.py --checkpoint_path "${final_checkpoint_container}" --robot s10 \
        --output_path "${final_actor_container}"
    rc=$?
    if (( rc != 0 )); then
        printf '%s\n' "final actor export failed" >"${branch_dir}/FAILED"
        aggregate
        continue
    fi

    run_compose "${branch}" heldout "s10-ab-${branch%-seed42}-heldout" "${branch_dir}/heldout.log" \
        scripts/reinforcement_learning/rsl_rl/play.py --headless --task "${stage2_task}" --num_envs 6 --seed 10042 \
        --checkpoint "${final_checkpoint_container}" --s10_collision_eval "${CONTAINER_ROOT}/logs/s10_collision_ablation_queue/${branch}/heldout.json"
    heldout_rc=$?
    run_compose "${branch}" matrix "s10-ab-${branch%-seed42}-matrix" "${branch_dir}/matrix.log" \
        scripts/reinforcement_learning/rsl_rl/play.py --headless --task Stairs-Stable-57D-Deeprobotics-S10-v0 \
        --num_envs 132 --seed 10042 --checkpoint "${final_checkpoint_container}" \
        --s10_stairs_matrix "${CONTAINER_ROOT}/logs/s10_collision_ablation_queue/${branch}/stairs_matrix.json"
    matrix_rc=$?
    if (( heldout_rc != 0 || matrix_rc != 0 )); then
        printf 'heldout rc=%s matrix rc=%s\n' "${heldout_rc}" "${matrix_rc}" >"${branch_dir}/FAILED"
        aggregate
        continue
    fi

    mkdir -p "${branch_dir}/wp18"
    control="${branch%-seed42}"
    control="${control##*-}"
    router="${ROOT}/scripts/tools/s10_wp18_router_${control}.yaml"
    wp18_container="s10-ab-${branch%-seed42}-wp18"
    wp18_started=$(now)
    if docker inspect "${wp18_container}" >/dev/null 2>&1 && [[ "$(docker inspect -f '{{.State.Running}}' "${wp18_container}")" == true ]]; then
        wp18_rc=75
    else
        docker rm "${wp18_container}" >/dev/null 2>&1 || true
        docker run --rm --name "${wp18_container}" --network bridge \
        -v "${RACING_ROOT}:/ws" -v "${RACING_BUILD_VOLUME}:/opt/s10-build" \
        -v "${final_actor}:/ws/upstream/goai_embodied_future_material/src/S10_sdk_deploy/policy/stairs57/policy.onnx:ro" \
        -v "${router}:/tmp/s10_wp18_router.yaml:ro" -v "${branch_dir}/wp18:/ab-results" \
        -w /ws -e ROS_DOMAIN_ID="$((142 + index))" -e S10_USE_VIEWER=0 \
        -e S10_BUILD_BASE=/opt/s10-build/build -e S10_INSTALL_BASE=/opt/s10-build/install -e S10_LOG_BASE=/opt/s10-build/log \
        "${RACING_IMAGE}" scripts/run_segment.sh --start 17 --end 19 --seeds 1 --seed-from 42 --max-time 180 \
        --out /ab-results --tag "${branch}" --router --router-params /tmp/s10_wp18_router.yaml \
        >"${branch_dir}/wp18.log" 2>&1
        wp18_rc=$?
    fi
    status "${branch}" wp18 "${wp18_container}" "" "${wp18_started}" "$(now)" "${wp18_rc}" "${final_checkpoint}" "${branch_dir}/wp18" ""

    rm -f "${branch_dir}/FAILED"
    : >"${branch_dir}/SUCCESS"
    status "${branch}" complete "" "" "" "$(now)" 0 "${final_checkpoint}" "${branch_dir}/heldout.json" "wp18_rc=${wp18_rc}"
    aggregate
done

if [[ -n "${queue_stop}" ]]; then
    printf '%s\n' "${queue_stop}" >"${QUEUE_ROOT}/SYSTEM_STOP"
fi
aggregate
status queue finished "" "" "" "$(now)" "$([[ -n "${queue_stop}" ]] && echo 1 || echo 0)" "" "${QUEUE_ROOT}/summary.json" "${queue_stop:-all runnable branches processed}"
