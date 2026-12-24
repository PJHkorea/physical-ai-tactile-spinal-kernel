/* %%writefile fluxmesh_3d_core.h  */

/**
 * @file fluxmesh_3d_core.h
 * @brief 3D Non-Planar Tactile & Joint Scalar Engine (Bare-Metal, Lock-Free, Branchless).
 *
 * @details Matrix-free, lock-free hybrid scalar kernel for 3D curved sensor arrays.
 *          Integrates a 32-bit single-precision local state filter with a 64-bit
 *          double-precision 3D tangent-plane cross-product (n x G) rerouting solver.
 *
 * @attention [COMPILER & HARDWARE CONSTRAINTS]
 * 1. Compile with '-O2' or '-O3' adhering strictly to IEEE-754 floating-point semantics.
 * 2. Do NOT use '-ffast-math' or '-Ofast' (prevents elimination of NaN self-inequality
 *    checks and volatile memory access ordering).
 */

#ifndef FLUXMESH_3D_CORE_H
#define FLUXMESH_3D_CORE_H

#include <stdint.h>
#include <stdbool.h>

/* Compile-time maximum neighbor count for unstructured 3D surface meshes */
#define FLUXMESH_3D_MAX_NEIGHBORS 6
#define FLUXMESH_3D_INVALID_IDX   0xFFFFu
#define FLUXMESH_3D_DEAD_SIGNAL   (-99.0f)

/* ========================================================================== */
/* [LAYER 1] 32-BIT PERIPHERAL CELL CORE (Local State Filter & Fault Latch)    */
/* ========================================================================== */

typedef struct {
    float    s0;        /* Filtered state estimate (in-phase component) */
    float    s1;        /* Orthogonal state estimate (quadrature component) */
    float    cov0;      /* Joseph-form error covariance diagonal element 0 */
    float    cov1;      /* Symmetric error covariance element 1 */
    uint32_t blast_cnt; /* Consecutive out-of-range fault counter */
    bool     isolated;  /* Permanent fault isolation latch */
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
    /* [GUARD 1] Detect IEEE-754 NaN or input out-of-range saturation (+/- 1e6f) */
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

    /* 2D orthogonal state rotation prediction */
    float pred0 = (cos_w * cell->s0) - (sin_w * cell->s1);
    float pred1 = (sin_w * cell->s0) + (cos_w * cell->s1);

    /* Scalar Joseph-form covariance update (guarantees positive semi-definiteness) */
    float gain  = cell->cov0 / (cell->cov0 + 1.0f);
    float one_k = 1.0f - gain;
    cell->cov0  = (one_k * cell->cov0 * one_k) + (gain * gain);
    cell->cov1  = cell->cov0;

    /* Pade [1/2] rational nonlinear bandpass energy gating */
    float energy = (raw_in * raw_in) * 0.01f;
    float gate   = (6.0f * energy) / (12.0f + (energy * energy));

    cell->s0 = pred0 + (gain * (raw_in - pred0)) * gate;
    cell->s1 = pred1;

    return cell->s0;
}

/* ========================================================================== */
/* [LAYER 2] 64-BIT 3D SURFACE MESH CORE (3D Tangent Cross-Product Routing)   */
/* ========================================================================== */

/**
 * @struct MeshTopo3D_ROM
 * @brief Immutable 3D topological geometry table pre-computed from CAD/URDF meshes.
 */
typedef struct {
    uint16_t nbr_idx[FLUXMESH_3D_MAX_NEIGHBORS]; /* Neighbor node indices (0xFFFF if unassigned) */
    double   inv_d2[FLUXMESH_3D_MAX_NEIGHBORS];  /* Inverse-square Euclidean distance weights (1 / d^2) */
    double   ux[FLUXMESH_3D_MAX_NEIGHBORS];      /* Unit direction vector X toward neighbor */
    double   uy[FLUXMESH_3D_MAX_NEIGHBORS];      /* Unit direction vector Y toward neighbor */
    double   uz[FLUXMESH_3D_MAX_NEIGHBORS];      /* Unit direction vector Z toward neighbor */
    double   nx;                                 /* Local surface unit normal X */
    double   ny;                                 /* Local surface unit normal Y */
    double   nz;                                 /* Local surface unit normal Z */
    double   px, py, pz;                         /* Node 3D Cartesian coordinates (for r x V moment) */
} MeshTopo3D_ROM;

/**
 * @struct MeshVec3D_64
 * @brief 3D rerouted flow vector constrained to the local surface tangent plane.
 */
typedef struct {
    double dx;
    double dy;
    double dz;
} MeshVec3D_64;

typedef struct {
    double field_depth; /* Squared magnitude of the 3D spatial gradient (|G|^2) */
    double cov0;        /* 64-bit double-precision Joseph-form error covariance */
    bool   rerouting;   /* Active rerouting flag triggered by adjacent node faults */
} MeshNode3D_64;

static inline void fluxmesh_3d_node_init(MeshNode3D_64* const node) {
    node->field_depth = 0.0;
    node->cov0        = 1.0;
    node->rerouting   = false;
}

/**
 * @brief Masks faulted nodes (-99.0f) on an unstructured 3D surface and computes
 *        a tangent-plane rerouting vector via normal cross-product (n x G).
 *
 * @param node        Pointer to the 64-bit mesh node state
 * @param topo        Pointer to the pre-computed 3D topological geometry table in ROM
 * @param all_signals Pointer to the Layer 1 output buffer (requires valid allocation of at least 1 element)
 * @param num_nodes   Total number of sensor nodes for bounds checking
 * @return            3D rerouted flow vector constrained to the local tangent plane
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

    /* Fixed 6-neighbor branchless loop: eliminates jump instructions to enable full unrolling */
    for (uint32_t k = 0u; k < FLUXMESH_3D_MAX_NEIGHBORS; ++k) {
        uint16_t raw_idx = topo->nbr_idx[k];
        bool     in_bounds = (raw_idx != FLUXMESH_3D_INVALID_IDX) & (raw_idx < num_nodes);

        /* Branchless fallback to index 0 on out-of-bounds, subsequently zeroed via weight masking */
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

    /* 64-bit Joseph-form covariance update */
    double gain  = node->cov0 / (node->cov0 + 1.0);
    double one_k = 1.0 - gain;
    node->cov0   = (one_k * node->cov0 * one_k) + (gain * gain);

    /* Inverse-quadratic normalization to prevent divide-by-zero singularities */
    node->field_depth = (gx * gx) + (gy * gy) + (gz * gz);
    double scale      = 1.0 / (1.0 + node->field_depth);

    /* 3D tangent-plane curl routing: V_curl = (Normal x Gradient) * scale
     * Rotates the spatial gradient by 90 degrees about the surface normal (nx, ny, nz) */
    out_vec.dx = ((topo->ny * gz) - (topo->nz * gy)) * scale;
    out_vec.dy = ((topo->nz * gx) - (topo->nx * gz)) * scale;
    out_vec.dz = ((topo->nx * gy) - (topo->ny * gx)) * scale;

    return out_vec;
}

#endif /* FLUXMESH_3D_CORE_H */

