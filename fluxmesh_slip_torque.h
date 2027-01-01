/* %%writefile fluxmesh_slip_torque.h */
/**
 * @file fluxmesh_slip_torque.h
 * @brief Lock-Free, Branchless Incipient Slip Detector & Fast-Grip Torque Compensator.
 *        Combines 3D tangent-plane rotational moments (r x V) and gravity-aligned
 *        pure translational shear summation (sum V) without sqrt() or acos().
 */

#ifndef FLUXMESH_SLIP_TORQUE_H
#define FLUXMESH_SLIP_TORQUE_H

#include <stdint.h>
#include <stdbool.h>
#include "fluxmesh_3d_core.h"

/* Default tunable slip detection and asymmetric ratchet parameters */
#define FLUXMESH_DEFAULT_SLIP_THRESHOLD   0.12
#define FLUXMESH_DEFAULT_GRIP_GAIN        1.85
#define FLUXMESH_DEFAULT_DECAY_RATE       0.995
#define FLUXMESH_SURGE_WEIGHT             0.25

/* Translational shear (gravity-aligned pure slip) constants */
#define FLUXMESH_DEFAULT_TRANS_THRESH2    0.02
#define FLUXMESH_TRANS_ACCEL_HYSTERESIS   0.99
#define FLUXMESH_TRANS_GAIN_SCALE         0.015

/* Safe runtime parameter bounds guarding against high-level AI hallucinations */
#define FLUXMESH_MIN_SLIP_THRESHOLD       1e-4
#define FLUXMESH_MAX_SLIP_THRESHOLD       10.0
#define FLUXMESH_MIN_GRIP_GAIN            0.0
#define FLUXMESH_MAX_GRIP_GAIN            10.0
#define FLUXMESH_MIN_DECAY_RATE           0.0
#define FLUXMESH_MAX_DECAY_RATE           0.9999 /* Strictly < 1.0 to guarantee exponential stability */

/* Numerical stability guards (division-by-zero and noise floor thresholds) */
#define FLUXMESH_CROSS_DENOM_EPS          1e-12
#define FLUXMESH_SURGE_DENOM_EPS          1e-6
#define FLUXMESH_MIN_MOMENT_NORM2         1e-11

typedef struct {
    MeshVec3D_64 prev_net_curl;    /* Aggregated 3D curl moment vector (r x V) from previous tick */
    double       prev_norm2;       /* Cached squared magnitude of previous rotational moment */
    double       prev_trans_norm2; /* Cached squared magnitude of previous translational shear (sum V) */
    double       slip_score;       /* Current combined incipient slip metric */
    double       torque_boost_nm;  /* Additive corrective grip torque (Nm) */
    double       max_torque_nm;    /* Actuator physical upper torque limit (Nm) */
    uint32_t     active_cells;     /* Current count of operational sensor channels */
    bool         prev_any_reroute; /* Previous tick active rerouting state */

    /* Runtime tunable control gains (adjustable per object material) */
    double       slip_threshold;   /* Rotational incipient slip trigger threshold */
    double       trans_thresh2;    /* Squared translational shear trigger threshold */
    double       grip_gain;        /* Fast-grip corrective torque gain */
    double       decay_rate;       /* Slow-release exponential decay factor */
} SlipTorqueController;

static inline void fluxmesh_slip_ctrl_init(
    SlipTorqueController* const ctrl,
    double max_safe_torque_nm
) {
    ctrl->prev_net_curl    = (MeshVec3D_64){ 0.0, 0.0, 0.0 };
    ctrl->prev_norm2       = 0.0;
    ctrl->prev_trans_norm2 = 0.0;
    ctrl->slip_score       = 0.0;
    ctrl->torque_boost_nm  = 0.0;
    ctrl->max_torque_nm    = (max_safe_torque_nm > 0.0) ? max_safe_torque_nm : 0.0;
    ctrl->active_cells     = 0u;
    ctrl->prev_any_reroute = false;

    ctrl->slip_threshold   = FLUXMESH_DEFAULT_SLIP_THRESHOLD;
    ctrl->trans_thresh2    = FLUXMESH_DEFAULT_TRANS_THRESH2;
    ctrl->grip_gain        = FLUXMESH_DEFAULT_GRIP_GAIN;
    ctrl->decay_rate       = FLUXMESH_DEFAULT_DECAY_RATE;
}

/**
 * @brief Safely updates runtime adaptive gains from high-level AI planners (VLA).
 *        Rejects IEEE-754 NaN inputs and clamps parameters within bounded stability limits.
 *
 * @param ctrl            Pointer to slip torque controller state
 * @param slip_threshold  New incipient slip trigger threshold
 * @param grip_gain       New fast-grip corrective torque gain
 * @param decay_rate      New slow-release exponential decay factor (clamped < 1.0)
 * @return                true if valid parameters were applied, false if NaN was rejected
 */
static inline bool fluxmesh_slip_set_gains(
    SlipTorqueController* const ctrl,
    double slip_threshold,
    double grip_gain,
    double decay_rate
) {
    /* [GUARD 1] Reject IEEE-754 NaN inputs without corrupting active controller state */
    if ((slip_threshold != slip_threshold) ||
        (grip_gain != grip_gain) ||
        (decay_rate != decay_rate)) {
        return false;
    }

    /* [GUARD 2] Clamp slip threshold to prevent zero-threshold noise triggering */
    if (slip_threshold < FLUXMESH_MIN_SLIP_THRESHOLD) {
        slip_threshold = FLUXMESH_MIN_SLIP_THRESHOLD;
    } else if (slip_threshold > FLUXMESH_MAX_SLIP_THRESHOLD) {
        slip_threshold = FLUXMESH_MAX_SLIP_THRESHOLD;
    }

    /* [GUARD 3] Clamp grip gain to prevent inverted release or violent torque spikes */
    if (grip_gain < FLUXMESH_MIN_GRIP_GAIN) {
        grip_gain = FLUXMESH_MIN_GRIP_GAIN;
    } else if (grip_gain > FLUXMESH_MAX_GRIP_GAIN) {
        grip_gain = FLUXMESH_MAX_GRIP_GAIN;
    }

    /* [GUARD 4] Strictly bound decay_rate < 1.0 to prevent exponential torque divergence */
    if (decay_rate < FLUXMESH_MIN_DECAY_RATE) {
        decay_rate = FLUXMESH_MIN_DECAY_RATE;
    } else if (decay_rate > FLUXMESH_MAX_DECAY_RATE) {
        decay_rate = FLUXMESH_MAX_DECAY_RATE;
    }

    ctrl->slip_threshold = slip_threshold;
    ctrl->grip_gain      = grip_gain;
    ctrl->decay_rate     = decay_rate;
    return true;
}

/**
 * @brief Aggregates N-channel 3D tangent curl vectors to detect both rotational
 *        and pure translational (gravity-aligned) incipient slip in O(1) time.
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

    MeshVec3D_64 net       = { 0.0, 0.0, 0.0 };
    MeshVec3D_64 trans_sum = { 0.0, 0.0, 0.0 };
    uint32_t alive         = 0u;
    uint32_t reroute_acc   = 0u;

    /* 1. Single-pass branchless summation of rotational moment (r x V) and translational shear (sum V) */
    for (uint16_t i = 0u; i < num_sensors; ++i) {
        uint32_t is_alive = (uint32_t)(!cells[i].isolated);
        double   w_alive  = (double)is_alive;

        alive       += is_alive;
        reroute_acc |= (is_alive & (uint32_t)nodes[i].rerouting);

        /* Cross-product moment r x V detects rotational/eccentric slip */
        net.dx += ((topo[i].py * vecs[i].dz) - (topo[i].pz * vecs[i].dy)) * w_alive;
        net.dy += ((topo[i].pz * vecs[i].dx) - (topo[i].px * vecs[i].dz)) * w_alive;
        net.dz += ((topo[i].px * vecs[i].dy) - (topo[i].py * vecs[i].dx)) * w_alive;

        /* Direct vector summation detects uniform gravity-aligned translational slip */
        trans_sum.dx += vecs[i].dx * w_alive;
        trans_sum.dy += vecs[i].dy * w_alive;
        trans_sum.dz += vecs[i].dz * w_alive;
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

    /* 2A. Square-root-free cross-product angular spin detection (Rotational Slip) */
    double curr_norm2 = (net.dx * net.dx) + (net.dy * net.dy) + (net.dz * net.dz);

    double cx = (ctrl->prev_net_curl.dy * net.dz) - (ctrl->prev_net_curl.dz * net.dy);
    double cy = (ctrl->prev_net_curl.dz * net.dx) - (ctrl->prev_net_curl.dx * net.dz);
    double cz = (ctrl->prev_net_curl.dx * net.dy) - (ctrl->prev_net_curl.dy * net.dx);
    double cross_norm2 = (cx * cx) + (cy * cy) + (cz * cz);

    double denom      = (ctrl->prev_norm2 * curr_norm2) + FLUXMESH_CROSS_DENOM_EPS;
    double sin2_theta = cross_norm2 / denom;

    double norm_diff   = curr_norm2 - ctrl->prev_norm2;
    double surge_score = (norm_diff > 0.0) ? (norm_diff / (ctrl->prev_norm2 + FLUXMESH_SURGE_DENOM_EPS)) : 0.0;
    double raw_rot_slip = sin2_theta + (surge_score * FLUXMESH_SURGE_WEIGHT);

    /* Branchless mask suppressing false positives during topology transitions */
    bool is_valid_topo = (any_reroute == ctrl->prev_any_reroute) & (alive == prev_alive);
    bool is_valid_rot  = is_valid_topo & (curr_norm2 >= FLUXMESH_MIN_MOMENT_NORM2);

    double rot_slip_score = (double)is_valid_rot * raw_rot_slip;

    /* 2B. Square-root-free translational shear detection with anti-crush deceleration cutoff */
    double curr_trans_norm2 = (trans_sum.dx * trans_sum.dx) +
                              (trans_sum.dy * trans_sum.dy) +
                              (trans_sum.dz * trans_sum.dz);

    /* IEEE-754 NaN-safe & branchless check: active only when shear exceeds threshold AND is not decaying */
    bool is_trans_active = is_valid_topo &
                           (curr_trans_norm2 > ctrl->trans_thresh2) &
                           (curr_trans_norm2 >= (ctrl->prev_trans_norm2 * FLUXMESH_TRANS_ACCEL_HYSTERESIS));

    double trans_excess      = (curr_trans_norm2 - ctrl->trans_thresh2) * FLUXMESH_TRANS_GAIN_SCALE;
    double trans_slip_metric = (double)is_trans_active * trans_excess;

    /* Unified telemetry slip score (rotational + scaled translational) */
    ctrl->slip_score = rot_slip_score + trans_slip_metric;

    /* 3. Branchless asymmetric ratchet torque compensation (fast-grip, slow-release) */
    bool   is_rot_slipping   = (rot_slip_score > ctrl->slip_threshold);
    double rot_excess        = (double)is_rot_slipping * (rot_slip_score - ctrl->slip_threshold);
    double total_excess      = rot_excess + trans_slip_metric;

    bool   is_any_slipping   = is_rot_slipping | is_trans_active;
    double boosted_torque    = ctrl->torque_boost_nm + (total_excess * ctrl->grip_gain);
    double decayed_torque    = ctrl->torque_boost_nm * ctrl->decay_rate;

    ctrl->torque_boost_nm    = is_any_slipping ? boosted_torque : decayed_torque;

    /* Update state history */
    ctrl->prev_net_curl      = net;
    ctrl->prev_norm2         = curr_norm2;
    ctrl->prev_trans_norm2   = curr_trans_norm2;
    ctrl->prev_any_reroute   = any_reroute;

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
