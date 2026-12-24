
/* %%writefile multi_finger_demo.c */
/**
 * @file multi_finger_demo.c
 * @brief 5-Finger (80-Channel) Dexterous Hand Multi-Cluster Spinal Kernel & Orchestrator Demo
 *
 * @note [KR] 5개 손가락(각 16채널 = 총 80채널)이 독립된 3D 척수 반사 그리드로 동작하며,
 *       상위 오케스트라가 각 손가락의 결함 격리 및 미끄러짐 상태를 종합해 협응 파지 토크를 조율합니다.
 *
 * Compile & Run:
 *   gcc -O3 -Wall multi_finger_demo.c -lm -o multi_finger_bench && ./multi_finger_bench
 */

#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "fluxmesh_3d_core.h"
#include "fluxmesh_slip_torque.h"

#define NUM_FINGERS        5
#define RING_COUNT         4
#define SECT_COUNT         4
#define SENSORS_PER_FINGER (RING_COUNT * SECT_COUNT) /* 손가락당 16채널 */
#define TOTAL_SENSORS      (NUM_FINGERS * SENSORS_PER_FINGER) /* 총 80채널 */

#define PI_VAL             3.14159265358979323846

/* 손가락별 물리적 규격 (엄지, 검지, 중지, 약지, 소지) */
static const char* FINGER_NAMES[NUM_FINGERS] = {
    "Thumb ", "Index ", "Middle", "Ring  ", "Pinky "
};

static const double FINGER_RADII_MM[NUM_FINGERS] = {
    11.5, 9.5, 10.0, 9.2, 8.0
};

static const double FINGER_PITCH_MM[NUM_FINGERS] = {
    7.0, 8.0, 8.5, 8.0, 6.5
};

/* 손가락별 기본 파지 토크 및 최대 안전 한계 (Nm) */
static const double FINGER_BASE_TORQUE[NUM_FINGERS] = {
    2.20, 1.50, 1.50, 1.20, 0.90
};

static const double FINGER_MAX_TORQUE[NUM_FINGERS] = {
    6.00, 4.50, 4.50, 3.80, 3.00
};

/* 손가락별 3D ROM 기하학 테이블 및 런타임 상태 구조체 */
typedef struct {
    MeshTopo3D_ROM       topo_rom[SENSORS_PER_FINGER];
    TactileCell32        cells[SENSORS_PER_FINGER];
    MeshNode3D_64        nodes[SENSORS_PER_FINGER];
    float                layer1_out[SENSORS_PER_FINGER];
    MeshVec3D_64         layer2_vec[SENSORS_PER_FINGER];
    SlipTorqueController torque_ctrl;
    double               cmd_torque_nm;
    bool                 is_degraded;
} FingerCluster;

/* 상위 비침습적 멀티 핑거 오케스트라 상태 */
typedef struct {
    double   hand_total_torque_nm;
    double   max_hand_slip_score;
    uint32_t total_alive_channels;
    uint32_t degraded_finger_mask;
    double   coop_assist_ratio; /* 결함 손가락 발생 시 인접 손가락 보상 협응 계수 */
} HandOrchestrator;

static void build_finger_cluster_rom(FingerCluster* const fc, double radius_mm, double pitch_mm) {
    double pos[SENSORS_PER_FINGER][3];
    double norm[SENSORS_PER_FINGER][3];

    for (int r = 0; r < RING_COUNT; ++r) {
        double z = r * pitch_mm;
        for (int s = 0; s < SECT_COUNT; ++s) {
            int id = r * SECT_COUNT + s;
            double theta = (2.0 * PI_VAL * s) / SECT_COUNT;

            norm[id][0] = cos(theta);
            norm[id][1] = sin(theta);
            norm[id][2] = 0.0;

            pos[id][0] = radius_mm * norm[id][0];
            pos[id][1] = radius_mm * norm[id][1];
            pos[id][2] = z;
        }
    }

    const int dr[FLUXMESH_3D_MAX_NEIGHBORS] = {  0,  0,  1, -1,  1, -1 };
    const int ds[FLUXMESH_3D_MAX_NEIGHBORS] = {  1, -1,  0,  0,  1, -1 };

    for (int r = 0; r < RING_COUNT; ++r) {
        for (int s = 0; s < SECT_COUNT; ++s) {
            int id = r * SECT_COUNT + s;
            fc->topo_rom[id].nx = norm[id][0];
            fc->topo_rom[id].ny = norm[id][1];
            fc->topo_rom[id].nz = norm[id][2];
            fc->topo_rom[id].px = pos[id][0];
            fc->topo_rom[id].py = pos[id][1];
            fc->topo_rom[id].pz = pos[id][2];

            for (int k = 0; k < FLUXMESH_3D_MAX_NEIGHBORS; ++k) {
                int nr = r + dr[k];
                int ns = (s + ds[k] + SECT_COUNT) % SECT_COUNT;

                if (nr < 0 || nr >= RING_COUNT) {
                    fc->topo_rom[id].nbr_idx[k] = FLUXMESH_3D_INVALID_IDX;
                    fc->topo_rom[id].inv_d2[k]  = 0.0;
                    fc->topo_rom[id].ux[k]      = 0.0;
                    fc->topo_rom[id].uy[k]      = 0.0;
                    fc->topo_rom[id].uz[k]      = 0.0;
                    continue;
                }

                int nid = nr * SECT_COUNT + ns;
                double dx = pos[nid][0] - pos[id][0];
                double dy = pos[nid][1] - pos[id][1];
                double dz = pos[nid][2] - pos[id][2];
                double d2 = (dx * dx) + (dy * dy) + (dz * dz);
                double dist = sqrt(d2);

                fc->topo_rom[id].nbr_idx[k] = (uint16_t)nid;
                fc->topo_rom[id].inv_d2[k]  = 1.0 / d2;
                fc->topo_rom[id].ux[k]      = dx / dist;
                fc->topo_rom[id].uy[k]      = dy / dist;
                fc->topo_rom[id].uz[k]      = dz / dist;
            }
        }
    }
}

static void finger_cluster_init(FingerCluster* const fc, int finger_idx) {
    build_finger_cluster_rom(fc, FINGER_RADII_MM[finger_idx], FINGER_PITCH_MM[finger_idx]);
    for (int i = 0; i < SENSORS_PER_FINGER; ++i) {
        fluxmesh_3d_cell_init(&fc->cells[i]);
        fluxmesh_3d_node_init(&fc->nodes[i]);
        fc->layer1_out[i] = 0.0f;
    }
    fluxmesh_slip_ctrl_init(&fc->torque_ctrl, FINGER_MAX_TORQUE[finger_idx]);
    fc->cmd_torque_nm = FINGER_BASE_TORQUE[finger_idx];
    fc->is_degraded   = false;
}

/**
 * @brief 상위 비침습적 오케스트라 조율 함수:
 *        각 손가락의 독립 척수 커널 출력만 관찰하여 전체 파지 협응(Co-op Assist)을 수행합니다.
 */
static inline void orchestrator_coordinate_hand(
    HandOrchestrator* const orch,
    FingerCluster hand[NUM_FINGERS]
) {
    uint32_t alive_sum   = 0u;
    uint32_t deg_mask    = 0u;
    double   max_slip    = 0.0;
    double   total_trq   = 0.0;

    for (int f = 0; f < NUM_FINGERS; ++f) {
        uint32_t f_alive = hand[f].torque_ctrl.active_cells;
        alive_sum += f_alive;

        /* 손가락 내 센서가 1개라도 격리(16 미만)되면 해당 손가락을 열화(Degraded) 상태로 표시 */
        bool degraded = (f_alive < SENSORS_PER_FINGER);
        hand[f].is_degraded = degraded;
        deg_mask |= ((uint32_t)degraded << f);

        if (hand[f].torque_ctrl.slip_score > max_slip) {
            max_slip = hand[f].torque_ctrl.slip_score;
        }
    }

    /* 손상된 손가락이 있을 경우 건전한 손가락들의 협응 보조 비율 상향 (최대 +15%) */
    uint32_t lost_channels = TOTAL_SENSORS - alive_sum;
    double assist = 1.0 + ((double)lost_channels * 0.015);
    if (assist > 1.15) {
        assist = 1.15;
    }

    for (int f = 0; f < NUM_FINGERS; ++f) {
        /* 열화되지 않은 건전한 손가락들이 손상된 손가락의 파지력을 일부 분담 */
        double scale = hand[f].is_degraded ? 1.0 : assist;
        double adjusted = hand[f].cmd_torque_nm * scale;
        if (adjusted > FINGER_MAX_TORQUE[f]) {
            adjusted = FINGER_MAX_TORQUE[f];
        }
        hand[f].cmd_torque_nm = adjusted;
        total_trq += adjusted;
    }

    orch->total_alive_channels = alive_sum;
    orch->degraded_finger_mask = deg_mask;
    orch->max_hand_slip_score  = max_slip;
    orch->coop_assist_ratio    = assist;
    orch->hand_total_torque_nm = total_trq;
}

static inline uint64_t get_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int main(void) {
    FingerCluster    hand[NUM_FINGERS];
    HandOrchestrator orch = { 0 };

    for (int f = 0; f < NUM_FINGERS; ++f) {
        finger_cluster_init(&hand[f], f);
    }

    const float omega = (float)(2.0 * PI_VAL * 20.0 / 1000.0);
    const float cos_w = cosf(omega);
    const float sin_w = sinf(omega);

    printf("==============================================================================================\n");
    printf(" [5-FINGER (80-CH) DEXTEROUS HAND] Multi-Cluster 3D Spinal Kernel & Orchestrator Verification\n");
    printf("==============================================================================================\n");

    /* 시나리오 타임라인 (140 Ticks @ 1 kHz)
     * - Tick 000 ~ 029 : 5개 손가락 균형 정밀 파지 (80/80 채널 정상)
     * - Tick 030 ~ 042 : [이벤트 1] 무거운 원통 물체 전체 미끄러짐 -> 5개 손가락 동시 반사 증폭
     * - Tick 070 ~ 095 : [이벤트 2] 중지(Middle, #2) 센서 3개 동시 파손(EMP) -> 중지 격리 + 타 손가락 협응 분담
     * - Tick 100 ~ 115 : [이벤트 3] 중지 손상 상태(77/80채널)에서 2차 비틀림 미끄러짐 복합 발생 */
    for (int tick = 0; tick < 140; ++tick) {
        double z_shift   = 1.5;
        double phi_shift = 1.2;
        const char* status = "Balanced 5-Finger Grip";

        if (tick >= 30 && tick <= 42) {
            double dt = (double)(tick - 30);
            z_shift   = 1.5 - 0.15 * dt;
            phi_shift = 1.2 + 0.24 * dt;
            status    = "EVENT 1: Global Slip  ";
        } else if (tick >= 70 && tick < 100) {
            status    = "EVENT 2: Middle Fault ";
        } else if (tick >= 100 && tick <= 115) {
            double dt = (double)(tick - 100);
            z_shift   = 1.5 - 0.16 * dt;
            phi_shift = 1.2 - 0.26 * dt;
            status    = "EVENT 3: Fault + Slip ";
        } else if (tick > 115) {
            status    = "Co-op Recovery Hold   ";
        }

        /* 1. 5개 손가락 독립 척수 커널 실행 (병렬/무잠금 데이터 플레인) */
        for (int f = 0; f < NUM_FINGERS; ++f) {
            for (int i = 0; i < SENSORS_PER_FINGER; ++i) {
                int r = i / SECT_COUNT;
                int s = i % SECT_COUNT;
                double theta = (2.0 * PI_VAL * s) / SECT_COUNT;

                double dz_err   = (double)r - z_shift;
                double dphi     = sin(theta - (phi_shift + 0.15 * f));
                float raw_press = (float)((15.0 + f * 0.8) * exp(-0.6 * (dz_err * dz_err + dphi * dphi)));

                /* Tick 70부터 중지(f=2)의 센서 #5, #6, #9에 동시 폭주 고장 주입 */
                if (f == 2 && tick >= 70 && (i == 5 || i == 6 || i == 9)) {
                    raw_press = 2.0e6f;
                }

                hand[f].layer1_out[i] = fluxmesh_3d_cell_step(&hand[f].cells[i], raw_press, cos_w, sin_w);
            }

            for (int i = 0; i < SENSORS_PER_FINGER; ++i) {
                hand[f].layer2_vec[i] = fluxmesh_3d_core_step(
                    &hand[f].nodes[i], &hand[f].topo_rom[i], hand[f].layer1_out, SENSORS_PER_FINGER
                );
            }

            hand[f].cmd_torque_nm = fluxmesh_slip_torque_step(
                &hand[f].torque_ctrl,
                hand[f].topo_rom,
                hand[f].layer2_vec,
                hand[f].nodes,
                hand[f].cells,
                SENSORS_PER_FINGER,
                FINGER_BASE_TORQUE[f]
            );
        }

        /* 2. 상위 오케스트라 비침습적 협응 조율 */
        orchestrator_coordinate_hand(&orch, hand);

        if (tick == 15 || tick == 31 || tick == 70 || tick == 81 || tick == 101 || tick == 130) {
            printf("[Tick %03d | %s] Alive:%2u/80 | MaxSlip:%6.3f | CoOp:x%.3f | HandTorque:%6.3f Nm\n",
                   tick, status, orch.total_alive_channels,
                   orch.max_hand_slip_score, orch.coop_assist_ratio, orch.hand_total_torque_nm);
            printf("   └─ Per-Finger Torque: ");
            for (int f = 0; f < NUM_FINGERS; ++f) {
                printf("%s=%.2fNm(%2u/16)%s",
                       FINGER_NAMES[f],
                       hand[f].cmd_torque_nm,
                       hand[f].torque_ctrl.active_cells,
                       (f < NUM_FINGERS - 1) ? " | " : "\n");
            }
        }
    }

    /* ========================================================================== */
    /* [80-CH FULL HAND WCET BENCHMARK] 100,000 Ticks (5 Fingers + Orchestrator)   */
    /* ========================================================================== */
    const uint64_t BENCH_TICKS = 100000ULL;
    volatile double sink = 0.0;

    uint64_t t0 = get_now_ns();
    for (uint64_t t = 0; t < BENCH_TICKS; ++t) {
        float sim_in = 14.0f + (float)(t & 0x07);
        for (int f = 0; f < NUM_FINGERS; ++f) {
            for (int i = 0; i < SENSORS_PER_FINGER; ++i) {
                hand[f].layer1_out[i] = fluxmesh_3d_cell_step(&hand[f].cells[i], sim_in, cos_w, sin_w);
            }
            for (int i = 0; i < SENSORS_PER_FINGER; ++i) {
                hand[f].layer2_vec[i] = fluxmesh_3d_core_step(
                    &hand[f].nodes[i], &hand[f].topo_rom[i], hand[f].layer1_out, SENSORS_PER_FINGER
                );
            }
            hand[f].cmd_torque_nm = fluxmesh_slip_torque_step(
                &hand[f].torque_ctrl,
                hand[f].topo_rom,
                hand[f].layer2_vec,
                hand[f].nodes,
                hand[f].cells,
                SENSORS_PER_FINGER,
                FINGER_BASE_TORQUE[f]
            );
        }
        orchestrator_coordinate_hand(&orch, hand);
        sink += orch.hand_total_torque_nm;
    }
    uint64_t t1 = get_now_ns();

    double avg_ns     = (double)(t1 - t0) / (double)BENCH_TICKS;
    double per_node   = avg_ns / (double)TOTAL_SENSORS;
    double budget_pct = (avg_ns / 1000000.0) * 100.0;

    printf("----------------------------------------------------------------------------------------------\n");
    printf(" [80-CH MULTI-FINGER WCET] 100,000 Ticks (5 Fingers x 16-Ch + Orchestrator)\n");
    printf(" -> Avg Full-Hand Latency : %.2f ns / tick (%.2f ns / 3D node)\n", avg_ns, per_node);
    printf(" -> 1 kHz Budget Usage    : %.4f %% (Budget: 1,000,000 ns)\n", budget_pct);
    printf(" -> Anti-DCE Sink         : %.6f\n", sink);
    printf("==============================================================================================\n");

    return 0;
}

/* !gcc -O3 -Wall multi_finger_demo.c -lm -o fluxmesh_3d_full_verify && ./fluxmesh_3d_full_verify */
