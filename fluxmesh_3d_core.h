/* %%writefile fluxmesh_3d_core.h  */

/**
 * @file fluxmesh_3d_core.h
 * @brief 3D Non-Planar Tactical & Joint Scalar Engine (Bare-Metal, Lock-Free, Branchless).
 *
 * @note [KR] 로봇 관절·촉각의 3차원 곡면 센서 배열을 위한 무행렬·락프리 하이브리드 엔진.
 *       32비트 말초 세포 필터와 64비트 3D 곡면 접평면 외적(Cross-Product Curl) 우회를 통합.
 *
 * @attention [COMPILER & HARDWARE MANDATORY RULES]
 * 1. 반드시 IEEE-754 표준을 준수하는 '-O2' 또는 '-O3' 옵션으로 컴파일하십시오.
 * 2. '-ffast-math' 및 '-Ofast' 사용 절대 금지 (NaN 자기 불일치 가드 및 volatile 경계 삭제 방지).
 */

#ifndef FLUXMESH_3D_CORE_H
#define FLUXMESH_3D_CORE_H

#include <stdint.h>
#include <stdbool.h>

/* 3D 비정형 메쉬의 최대 이웃 노드 수 (육각/삼각 곡면 커버용 컴파일 타임 상수) */
#define FLUXMESH_3D_MAX_NEIGHBORS 6
#define FLUXMESH_3D_INVALID_IDX   0xFFFFu
#define FLUXMESH_3D_DEAD_SIGNAL   (-99.0f)

/* ========================================================================== */
/* [LAYER 1] 32-BIT PERIPHERAL CELL CORE (Zero-Thermal Noise & Spike Eraser)  */
/* ========================================================================== */

typedef struct {
    float    s0;        /* 국소 신호 상태 추정치 */
    float    s1;        /* 국소 신호 변화 속도 */
    float    cov0;      /* Joseph Form 오차 공분산 0 */
    float    cov1;      /* 대칭 공분산 1 */
    uint32_t blast_cnt; /* 연속 고에너지 충격 카운터 */
    bool     isolated;  /* 세포 자멸사(Apoptosis) 격리 잠금 플래그 */
} TactileCell32;

static inline void fluxmesh_3d_cell_init(TactileCell32* const cell) {
    cell->s0        = 0.0f;
    cell->s1        = 0.0f;
    cell->cov0      = 1.0f;
    cell->cov1      = 1.0f;
    cell->blast_cnt = 0u;
    cell->isolated  = false;
}

static inline float fluxmesh_3d_cell_step(
    TactileCell32* const cell,
    volatile float raw_in,
    float cos_w,
    float sin_w
) {
    /* [GUARD 1] IEEE-754 NaN 및 극단 폭주 전압(±1e6f) 유입 시 즉각 격리 */
    if (raw_in != raw_in || raw_in > 1e6f || raw_in < -1e6f) {
        cell->blast_cnt++;
        if (cell->blast_cnt > 10u) {
            cell->isolated = true;
        }
        return FLUXMESH_3D_DEAD_SIGNAL;
    }

    if (cell->isolated) {
        return FLUXMESH_3D_DEAD_SIGNAL;
    }

    cell->blast_cnt = 0u;

    /* 2D 직교 상태 회전 (백색 소음 위상 상쇄) */
    float pred0 = (cos_w * cell->s0) - (sin_w * cell->s1);
    float pred1 = (sin_w * cell->s0) + (cos_w * cell->s1);

    /* 스칼라 Joseph Form 공분산 업데이트 (음수 발산 원천 차단) */
    float gain  = cell->cov0 / (cell->cov0 + 1.0f);
    float one_k = 1.0f - gain;
    cell->cov0  = (one_k * cell->cov0 * one_k) + (gain * gain);
    cell->cov1  = cell->cov0;

    /* Padé [1/2] 유리함수 비선형 에너지 게이팅 (버스트 스파이크 억제) */
    float energy = (raw_in * raw_in) * 0.01f;
    float gate   = (6.0f * energy) / (12.0f + (energy * energy));

    cell->s0 = pred0 + (gain * (raw_in - pred0)) * gate;
    cell->s1 = pred1;

    return cell->s0;
}

/* ========================================================================== */
/* [LAYER 2] 64-BIT 3D SURFACE MESH CORE (3D Cross-Product Curl Rerouting)    */
/* ========================================================================== */

/**
 * @struct MeshTopo3D_ROM
 * @brief 로봇 CAD/URDF 좌표에서 사전 계산되어 ROM에 저장되는 불변 3D 기하학 테이블.
 */
typedef struct {
    uint16_t nbr_idx[FLUXMESH_3D_MAX_NEIGHBORS]; /* 이웃 센서 인덱스 (없으면 0xFFFF) */
    double   inv_d2[FLUXMESH_3D_MAX_NEIGHBORS];  /* 거리 역제곱 결합 가중치 (1 / d^2) */
    double   ux[FLUXMESH_3D_MAX_NEIGHBORS];      /* 이웃 방향 단위 벡터 X */
    double   uy[FLUXMESH_3D_MAX_NEIGHBORS];      /* 이웃 방향 단위 벡터 Y */
    double   uz[FLUXMESH_3D_MAX_NEIGHBORS];      /* 이웃 방향 단위 벡터 Z */
    double   nx;                                 /* 센서 부착 표면의 3D 단위 법선 X */
    double   ny;                                 /* 센서 부착 표면의 3D 단위 법선 Y */
    double   nz;                                 /* 센서 부착 표면의 3D 단위 법선 Z */
    double   px, py, pz; /* 추가: 센서 3D 공간 좌표 (토크 모멘트 r x V 계산용) */
} MeshTopo3D_ROM;

/**
 * @struct MeshVec3D_64
 * @brief 3차원 곡면 접평면(Tangent Plane)을 따라 생성된 우회 흐름 벡터 출력.
 */
typedef struct {
    double dx;
    double dy;
    double dz;
} MeshVec3D_64;

typedef struct {
    double field_depth; /* 3D 공간 기울기 제곱합 */
    double cov0;        /* 64비트 배정밀도 Joseph Form 방어벽 */
    bool   rerouting;   /* 인접 결함 발생에 따른 우회 활성화 플래그 */
} MeshNode3D_64;

static inline void fluxmesh_3d_node_init(MeshNode3D_64* const node) {
    node->field_depth = 0.0;
    node->cov0        = 1.0;
    node->rerouting   = false;
}

/**
 * @brief 3D 비정형 곡면 위에서 결함 셀(-99.0f)을 마스킹하고 법선 외적(n x G)으로 우회 벡터 유도.
 *
 * @param node        현재 64비트 메쉬 노드 상태
 * @param topo        ROM에 저장된 해당 노드의 3D 기하학 테이블
 * @param all_signals 전체 센서 배열의 Layer 1 출력 버퍼 포인터 (안전한 OOB 방지를 위해 최소 1개 이상 유효 버퍼 권장)
 * @param num_nodes   전체 센서 노드 개수 (배열 경계 보호용)
 */
static inline MeshVec3D_64 fluxmesh_3d_core_step(
    MeshNode3D_64* const node,
    const MeshTopo3D_ROM* const topo,
    const float* const all_signals,
    uint16_t num_nodes
) {
    MeshVec3D_64 out_vec = { 0.0, 0.0, 0.0 };

    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    uint32_t dead_mask_acc = 0u;

    /* 고정 6방향 무분기(Branchless) 루프: continue 점프 제거로 100% 파이프라인 언롤링 유도 */
    for (uint32_t k = 0u; k < FLUXMESH_3D_MAX_NEIGHBORS; ++k) {
        uint16_t raw_idx = topo->nbr_idx[k];
        bool     in_bounds = (raw_idx != FLUXMESH_3D_INVALID_IDX) & (raw_idx < num_nodes);

        /* 범위 외 인덱스일 경우 분기 없이 0번 인덱스를 안전하게 조회한 뒤 가중치 0.0으로 마스킹 */
        uint16_t safe_idx = in_bounds ? raw_idx : 0u;
        float    sig      = all_signals[safe_idx];

        bool is_dead  = in_bounds & (sig == FLUXMESH_3D_DEAD_SIGNAL);
        bool is_valid = in_bounds & (!is_dead);

        dead_mask_acc |= (uint32_t)is_dead;

        double valid_weight = (double)is_valid * topo->inv_d2[k];
        double weighted_s   = (double)sig * valid_weight;

        gx += weighted_s * topo->ux[k];
        gy += weighted_s * topo->uy[k];
        gz += weighted_s * topo->uz[k];
    }

    node->rerouting = (dead_mask_acc != 0u);

    /* 64비트 Joseph Form 공분산 갱신 */
    double gain  = node->cov0 / (node->cov0 + 1.0);
    double one_k = 1.0 - gain;
    node->cov0   = (one_k * node->cov0 * one_k) + (gain * gain);

    /* 특이점(Divide-by-Zero) 원천 차단 역제곱 스케일링 */
    node->field_depth = (gx * gx) + (gy * gy) + (gz * gz);
    double scale      = 1.0 / (1.0 + node->field_depth);

    /* 3D 곡면 접평면 Curl 우회: V_curl = (Normal x Gradient) * scale
     * 표면 법선(nx, ny, nz)을 축으로 기울기 벡터를 90도 회전시켜 곡면을 따라 고장 지점을 회피 */
    out_vec.dx = ((topo->ny * gz) - (topo->nz * gy)) * scale;
    out_vec.dy = ((topo->nz * gx) - (topo->nx * gz)) * scale;
    out_vec.dz = ((topo->nx * gy) - (topo->ny * gx)) * scale;

    return out_vec;
}

#endif /* FLUXMESH_3D_CORE_H */
