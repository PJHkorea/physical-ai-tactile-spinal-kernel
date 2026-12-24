/**
 * @file fluxmesh_slip_torque.h
 * @brief Lock-Free, Branchless Incipient Slip Detector & Fast-Grip Torque Compensator.
 *        Uses 3D Tangent Curl Vector Spin without sqrt() or acos().
 */

#ifndef FLUXMESH_SLIP_TORQUE_H
#define FLUXMESH_SLIP_TORQUE_H

#include <stdint.h>
#include <stdbool.h>
#include "fluxmesh_3d_core.h"

typedef struct {
    MeshVec3D_64 prev_net_curl;    /* 직전 틱의 전체 그리드 합산 3D Curl 벡터 */
    double       prev_norm2;       /* 직전 벡터 크기 제곱 (캐싱하여 중복 연산 제거) */
    double       slip_score;       /* 현재 감지된 초기 미끄러짐 강도 (0.0 ~ 1.0) */
    double       torque_boost_nm;  /* 추가 보정 토크 (Nm) */
    double       max_torque_nm;    /* 하드웨어 모터 물리적 최대 토크 한계 (Fail-safe) */
    uint32_t     active_cells;     /* 현재 살아있는 정상 센서 수 */
    bool         prev_any_reroute; /* 직전 틱 우회 전이 상태 (결함 오탐 마스킹용) */
} SlipTorqueController;

static inline void fluxmesh_slip_ctrl_init(
    SlipTorqueController* const ctrl,
    double max_safe_torque_nm
) {
    ctrl->prev_net_curl    = (MeshVec3D_64){ 0.0, 0.0, 0.0 };
    ctrl->prev_norm2       = 0.0;
    ctrl->slip_score       = 0.0;
    ctrl->torque_boost_nm  = 0.0;
    ctrl->max_torque_nm    = (max_safe_torque_nm > 0.0) ? max_safe_torque_nm : 0.0;
    ctrl->active_cells     = 0u;
    ctrl->prev_any_reroute = false;
}

/**
 * @brief 16채널(또는 N채널) 3D Curl 벡터 필드를 통합해 미끄러짐을 감지하고 파지 토크를 보정합니다.
 *
 * @param ctrl          미끄러짐 제어기 상태
 * @param vecs          Layer 2에서 출력된 각 노드의 3D Curl 벡터 배열
 * @param nodes         Layer 2 노드 상태 배열 (결함 우회 플래그 확인용)
 * @param cells         Layer 1 셀 상태 배열 (생존 채널 카운트용)
 * @param num_sensors   전체 센서 채널 수
 * @param base_torque   상위 AI/오케스트라가 지시한 기본 파지 토크 (Nm)
 * @return double       안전 한계가 적용된 최종 모터 인가 토크 (Nm)
 */
static inline double fluxmesh_slip_torque_step(
    SlipTorqueController* const ctrl,
    const MeshVec3D_64* const vecs,
    const MeshNode3D_64* const nodes,
    const TactileCell32* const cells,
    uint16_t num_sensors,
    double base_torque
) {
    /* [GUARD] 상위 오케스트라의 기본 토크 지령 이상치(음수 또는 한계 초과) 사전 제한 */
    double safe_base = (base_torque < 0.0) ? 0.0 : base_torque;
    if (safe_base > ctrl->max_torque_nm) {
        safe_base = ctrl->max_torque_nm;
    }

    MeshVec3D_64 net = { 0.0, 0.0, 0.0 };
    uint32_t alive = 0u;
    uint32_t reroute_acc = 0u;

    /* 1. 무분기(Branchless) 3D 접평면 Curl 벡터 합산 (상수 시간 파이프라인 보장) */
    for (uint16_t i = 0u; i < num_sensors; ++i) {
        uint32_t is_alive = (uint32_t)(!cells[i].isolated);
        double   w_alive  = (double)is_alive;

        alive       += is_alive;
        reroute_acc |= (is_alive & (uint32_t)nodes[i].rerouting);

        net.dx += vecs[i].dx * w_alive;
        net.dy += vecs[i].dy * w_alive;
        net.dz += vecs[i].dz * w_alive;
    }

    bool any_reroute = (reroute_acc != 0u);
    ctrl->active_cells = alive;

    /* [FAIL-SAFE] 전체 센서의 50% 이상이 파괴되면 제어 불능으로 간주하고 안전 파지 유지 */
    if (alive < (num_sensors >> 1)) {
        ctrl->slip_score = 0.0;
        double safe_hold = safe_base + ctrl->torque_boost_nm;
        return (safe_hold > ctrl->max_torque_nm) ? ctrl->max_torque_nm : safe_hold;
    }

    /* 2. 무제곱근(No-sqrt) 외적 기반 방향 급변(Spin) 검출 */
    double curr_norm2 = (net.dx * net.dx) + (net.dy * net.dy) + (net.dz * net.dz);

    /* 외적: C = prev_net_curl x net */
    double cx = (ctrl->prev_net_curl.dy * net.dz) - (ctrl->prev_net_curl.dz * net.dy);
    double cy = (ctrl->prev_net_curl.dz * net.dx) - (ctrl->prev_net_curl.dx * net.dz);
    double cz = (ctrl->prev_net_curl.dx * net.dy) - (ctrl->prev_net_curl.dy * net.dx);
    double cross_norm2 = (cx * cx) + (cy * cy) + (cz * cz);

    /* sin^2(theta) = |A x B|^2 / (|A|^2 * |B|^2 + eps) */
    double denom = (ctrl->prev_norm2 * curr_norm2) + 1e-12;
    double sin2_theta = cross_norm2 / denom;

    /* 결함 우회가 방금 시작된 경계 틱(Edge) 또는 무접촉 미세 노이즈 구간 무분기 마스킹 */
    bool is_valid_slip = (any_reroute == ctrl->prev_any_reroute) & (curr_norm2 >= 1e-9);
    ctrl->slip_score   = (double)is_valid_slip * sin2_theta;

    /* 3. 무분기 비대칭 래칫 토크 보정 (Fast-Grip, Slow-Release)
     *    - 임계값(sin^2(theta) > 0.12, 약 20도 이상 급회전) 초과 시 즉각 파지력 증폭
     *    - 안정화 시 0.995 계수로 부드럽게 원래 토크로 복귀 */
    const double SLIP_THRESHOLD = 0.12;
    const double GRIP_GAIN      = 1.85; /* Nm per slip unit */

    bool   is_slipping    = (ctrl->slip_score > SLIP_THRESHOLD);
    double excess         = is_slipping ? (ctrl->slip_score - SLIP_THRESHOLD) : 0.0;
    double boosted_torque = ctrl->torque_boost_nm + (excess * GRIP_GAIN);
    double decayed_torque = ctrl->torque_boost_nm * 0.995; /* 1 kHz 기준 약 0.2초 시상수 감쇠 */

    ctrl->torque_boost_nm = is_slipping ? boosted_torque : decayed_torque;

    /* 상태 업데이트 */
    ctrl->prev_net_curl    = net;
    ctrl->prev_norm2       = curr_norm2;
    ctrl->prev_any_reroute = any_reroute;

    /* 4. 최종 토크 클램핑 (하드웨어 모터 보호 및 물체 파손 방지) */
    double final_torque = safe_base + ctrl->torque_boost_nm;
    if (final_torque > ctrl->max_torque_nm) {
        final_torque          = ctrl->max_torque_nm;
        ctrl->torque_boost_nm = ctrl->max_torque_nm - safe_base;
    } else if (final_torque < 0.0) {
        final_torque          = 0.0;
        ctrl->torque_boost_nm = 0.0;
    }

    return final_torque;
}

#endif /* FLUXMESH_SLIP_TORQUE_H */
