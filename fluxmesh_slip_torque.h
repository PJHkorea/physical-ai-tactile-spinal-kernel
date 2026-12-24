/* %%writefile fluxmesh_slip_torque.h */


/**
 * @file fluxmesh_slip_torque.h
 * @brief Lock-Free, Branchless Incipient Slip Detector & Fast-Grip Torque Compensator.
 *        Computes 3D tangent-plane rotational moments without sqrt() or acos().
 */

#ifndef FLUXMESH_SLIP_TORQUE_H
#define FLUXMESH_SLIP_TORQUE_H

#include <stdint.h>
#include <stdbool.h>
#include "fluxmesh_3d_core.h"

typedef struct {
    MeshVec3D_64 prev_net_curl;    /* Aggregated 3D curl moment vector from previous tick */
    double       prev_norm2;       /* Cached squared magnitude of previous moment vector */
    double       slip_score;       /* Current incipient slip metric */
    double       torque_boost_nm;  /* Additive corrective grip torque (Nm) */
    double       max_torque_nm;    /* Actuator physical upper torque limit (Nm) */
    uint32_t     active_cells;     /* Current count of operational sensor channels */
    bool         prev_any_reroute; /* Previous tick active rerouting state */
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
 * @brief Aggregates N-channel 3D tangent curl vectors to detect incipient slip
 *        and compute bounded corrective grip torque.
 *
 * @param ctrl          Pointer to slip torque controller state
 * @param topo          Pointer to pre-computed 3D sensor coordinates and geometry in ROM
 * @param vecs          Array of 3D tangent curl vectors output by Layer 2
 * @param nodes         Array of Layer 2 mesh node states
 * @param cells         Array of Layer 1 peripheral cell states
 * @param num_sensors   Total number of sensor channels
 * @param base_torque   Nominal grip torque command from high-level planner (Nm)
 * @return              Clamped actuator torque command (Nm)
 */
static inline double fluxmesh_slip_torque_step(
    SlipTorqueController* const ctrl,
    const MeshTopo3D_ROM* const topo,
    const MeshVec3D_64* const vecs,
    const MeshNode3D_64* const nodes,
    const TactileCell32* const cells,
    uint16_t num_sensors,
    double base_torque
) {
    /* [GUARD] Clamp high-level nominal torque command within valid physical bounds */
    double safe_base = (base_torque < 0.0) ? 0.0 : base_torque;
    if (safe_base > ctrl->max_torque_nm) {
        safe_base = ctrl->max_torque_nm;
    }

    MeshVec3D_64 net = { 0.0, 0.0, 0.0 };
    uint32_t alive = 0u;
    uint32_t reroute_acc = 0u;

    /* 1. Branchless 3D tangent curl rotational moment (r x V) summation */
    for (uint16_t i = 0u; i < num_sensors; ++i) {
        uint32_t is_alive = (uint32_t)(!cells[i].isolated);
        double   w_alive  = (double)is_alive;

        alive       += is_alive;
        reroute_acc |= (is_alive & (uint32_t)nodes[i].rerouting);

        /* Cross-product moment r x V prevents vector cancellation on symmetric geometries */
        net.dx += ((topo[i].py * vecs[i].dz) - (topo[i].pz * vecs[i].dy)) * w_alive;
        net.dy += ((topo[i].pz * vecs[i].dx) - (topo[i].px * vecs[i].dz)) * w_alive;
        net.dz += ((topo[i].px * vecs[i].dy) - (topo[i].py * vecs[i].dx)) * w_alive;
    }

    bool any_reroute    = (reroute_acc != 0u);
    uint32_t prev_alive = ctrl->active_cells;
    ctrl->active_cells  = alive;

    /* [FAIL-SAFE] Maintain bounded hold torque if operational sensor count drops below 50% */
    if (alive < (num_sensors >> 1)) {
        ctrl->slip_score = 0.0;
        double safe_hold = safe_base + ctrl->torque_boost_nm;
        return (safe_hold > ctrl->max_torque_nm) ? ctrl->max_torque_nm : safe_hold;
    }

    /* 2. Square-root-free cross-product angular spin detection */
    double curr_norm2 = (net.dx * net.dx) + (net.dy * net.dy) + (net.dz * net.dz);

    /* Cross product: C = prev_net_curl x net */
    double cx = (ctrl->prev_net_curl.dy * net.dz) - (ctrl->prev_net_curl.dz * net.dy);
    double cy = (ctrl->prev_net_curl.dz * net.dx) - (ctrl->prev_net_curl.dx * net.dz);
    double cz = (ctrl->prev_net_curl.dx * net.dy) - (ctrl->prev_net_curl.dy * net.dx);
    double cross_norm2 = (cx * cx) + (cy * cy) + (cz * cz);

    /* sin^2(theta) = |A x B|^2 / (|A|^2 * |B|^2 + eps) */
    double denom = (ctrl->prev_norm2 * curr_norm2) + 1e-12;
    double sin2_theta = cross_norm2 / denom;

    /* Combined angular rotation (sin2_theta) and tangential energy surge metric */
    double norm_diff   = curr_norm2 - ctrl->prev_norm2;
    double surge_score = (norm_diff > 0.0) ? (norm_diff / (ctrl->prev_norm2 + 1e-6)) : 0.0;
    double raw_slip    = sin2_theta + (surge_score * 0.25);

    /* Branchless mask suppressing false positives during topology transitions */
    bool is_valid_slip = (any_reroute == ctrl->prev_any_reroute) &
                         (alive == prev_alive) &
                         (curr_norm2 >= 1e-11);

    ctrl->slip_score   = (double)is_valid_slip * raw_slip;


    /* 3. Branchless asymmetric ratchet torque compensation (fast-grip, slow-release) */
    const double SLIP_THRESHOLD = 0.12;
    const double GRIP_GAIN      = 1.85;

    bool   is_slipping    = (ctrl->slip_score > SLIP_THRESHOLD);
    double excess         = is_slipping ? (ctrl->slip_score - SLIP_THRESHOLD) : 0.0;
    double boosted_torque = ctrl->torque_boost_nm + (excess * GRIP_GAIN);
    double decayed_torque = ctrl->torque_boost_nm * 0.995;

    ctrl->torque_boost_nm = is_slipping ? boosted_torque : decayed_torque;

    /* Update state history */
    ctrl->prev_net_curl    = net;
    ctrl->prev_norm2       = curr_norm2;
    ctrl->prev_any_reroute = any_reroute;

    /* 4. Final output torque saturation and integral anti-windup clamping */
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


