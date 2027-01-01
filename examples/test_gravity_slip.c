/* %%writefile test_gravity_slip.c */
/**
 * @file test_gravity_slip.c
 * @brief Closed-loop nonlinear physical plant verification for dual-mode
 *        (rotational + gravity-aligned translational) incipient slip control.
 *        Models torque-driven planetary gear backlash, Stribeck/Coulomb stiction,
 *        physical viscous joint damping, and viscoelastic object deformation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include "fluxmesh_3d_core.h"
#include "fluxmesh_slip_torque.h"

#define NUM_PLANT_SENSORS 4

typedef struct {
    /* Drivetrain & gear train states */
    double motor_angle;      /* Motor shaft angle (rad) */
    double motor_vel;        /* Motor shaft angular velocity (rad/s) */
    double joint_angle;      /* Output finger joint angle (rad) */
    double joint_vel;        /* Output joint angular velocity (rad/s) */
    double backlash_width;   /* Planetary gear backlash deadzone width (rad) */
    double static_friction;  /* Breakaway static friction torque (Nm) */
    double coulomb_friction; /* Kinetic Coulomb friction torque (Nm) */
    double viscous_damping;  /* Physical joint viscous damping coeff (Nm*s/rad) */

    /* Viscoelastic grasped object & tangential slip states */
    double obj_stiffness;    /* Contact normal stiffness (N/m) */
    double obj_damping;      /* Contact viscoelastic damping (N*s/m) */
    double friction_coeff;   /* Static friction coefficient (mu_s) */
    double base_gravity;     /* Nominal per-digit gravitational load (N) */
    double slip_vel;         /* Tangential downward slip velocity (m/s) */
    double slip_disp;        /* Cumulative tangential slip displacement (m) */
    double max_compression;  /* Peak normal surface deformation (m) */
} NonlinearPlant64;

/**
 * @brief Advances the 1 kHz nonlinear drivetrain and viscoelastic object plant
 *        by one timestep and updates 3D tactile tangent curl vectors.
 */
static void step_gravity_plant(
    NonlinearPlant64 *p,
    double motor_torque_nm,
    double external_perturbation_n,
    double dt,
    MeshVec3D_64 *out_vecs
) {
    const double finger_radius = 0.04;   /* Effective moment arm (40 mm) */
    const double rotor_inertia = 0.0005; /* Motor + gearbox reflected inertia (kg*m^2) */
    const double joint_inertia = 0.0020; /* Finger distal link inertia (kg*m^2) */
    double half_bl = p->backlash_width * 0.5;

    /* 1. Torque-driven planetary gear backlash deadzone traversal */
    double angle_diff = p->motor_angle - p->joint_angle;
    double transmitted_torque = 0.0;

    if (fabs(motor_torque_nm) > 1e-6) {
        double target_diff = copysign(half_bl, motor_torque_nm);
        if ((motor_torque_nm > 0.0 && angle_diff < half_bl) ||
            (motor_torque_nm < 0.0 && angle_diff > -half_bl)) {
            /* Free acceleration inside gear deadzone proportional to motor torque */
            double motor_acc = (motor_torque_nm - 0.005 * p->motor_vel) / rotor_inertia;
            p->motor_vel += motor_acc * dt;
            p->motor_angle += p->motor_vel * dt;
            transmitted_torque = 0.0;
        } else {
            /* Gear teeth engaged: synchronize velocities and transmit torque */
            p->motor_angle = p->joint_angle + target_diff;
            p->motor_vel = p->joint_vel;
            transmitted_torque = motor_torque_nm;
        }
    } else {
        p->motor_vel = p->joint_vel;
    }

    /* 2. Kelvin-Voigt viscoelastic normal force & reaction torque */
    double compression = fmax(0.0, p->joint_angle * finger_radius);
    if (compression > p->max_compression) {
        p->max_compression = compression;
    }
    double normal_force = fmax(0.0, (p->obj_stiffness * compression) +
                                    (p->obj_damping * p->joint_vel * finger_radius));
    double reaction_torque = normal_force * finger_radius;

    /* 3. Joint equation of motion with Stribeck/Coulomb stiction & physical viscous damping */
    double viscous_torque = p->viscous_damping * p->joint_vel;
    double drive_torque = transmitted_torque - reaction_torque - viscous_torque;
    double net_torque = drive_torque;

    if (fabs(p->joint_vel) < 1e-4) {
        if (fabs(drive_torque) <= p->static_friction) {
            net_torque = 0.0;
            p->joint_vel = 0.0;
        } else {
            net_torque = drive_torque - copysign(p->static_friction, drive_torque);
        }
    } else {
        net_torque = drive_torque - copysign(p->coulomb_friction, p->joint_vel);
    }

    double joint_acc = net_torque / joint_inertia;
    p->joint_vel += joint_acc * dt;
    p->joint_angle += p->joint_vel * dt;

    if (p->joint_angle < 0.0) {
        p->joint_angle = 0.0;
        p->joint_vel = 0.0;
    }

    /* 4. Gravity-aligned (-Z) tangential slip dynamics */
    double total_load = p->base_gravity + external_perturbation_n;
    double max_friction_force = p->friction_coeff * normal_force;

    if (total_load > max_friction_force) {
        double slip_acc = (total_load - max_friction_force) / 0.15; /* Per-digit load mass (0.15 kg) */
        p->slip_vel += slip_acc * dt;
    } else {
        /* Kinetic sliding arrest damping when static friction regains hold */
        double arrest_decel = (max_friction_force - total_load) / 0.15;
        p->slip_vel = fmax(0.0, p->slip_vel - arrest_decel * dt);
    }
    p->slip_disp += p->slip_vel * dt;

    /* 5. Uniform downward (-Z) tactile shear vector synthesis */
    double gravity_shear = p->slip_vel * 25.0;
    for (int i = 0; i < NUM_PLANT_SENSORS; i++) {
        out_vecs[i].dx = 0.0;
        out_vecs[i].dy = 0.0;
        out_vecs[i].dz = -gravity_shear;
    }
}

/**
 * @brief Executes a 3.0-second (3000-tick @ 1 kHz) closed-loop sweep for a given
 *        friction coefficient, object stiffness, and adaptive grip gain.
 */
static void run_gravity_slip_sweep(
    double mu_s,
    double stiffness,
    double nominal_crush_mm,
    double grip_gain
) {
    MeshTopo3D_ROM topo[NUM_PLANT_SENSORS] = {
        { .px =  0.010, .py =  0.005, .pz = 0.002 },
        { .px = -0.008, .py =  0.012, .pz = 0.003 },
        { .px =  0.006, .py = -0.011, .pz = 0.001 },
        { .px = -0.009, .py = -0.007, .pz = 0.004 }
    };
    MeshVec3D_64  vecs[NUM_PLANT_SENSORS]  = {0};
    MeshNode3D_64 nodes[NUM_PLANT_SENSORS] = {0};
    TactileCell32 cells[NUM_PLANT_SENSORS] = {0};

    SlipTorqueController ctrl;
    fluxmesh_slip_ctrl_init(&ctrl, 4.5);
    fluxmesh_slip_set_gains(&ctrl, 0.12, grip_gain, 0.995);

    /* Initialize plant in static pre-grasp equilibrium */
    double base_torque = 0.45;
    double init_force  = base_torque / 0.04;
    double init_comp   = init_force / stiffness;
    double init_angle  = init_comp / 0.04;

    NonlinearPlant64 plant = {
        .motor_angle      = init_angle + 0.0075,
        .motor_vel        = 0.0,
        .joint_angle      = init_angle,
        .joint_vel        = 0.0,
        .backlash_width   = 0.015,
        .static_friction  = 0.12,
        .coulomb_friction = 0.08,
        .viscous_damping  = 0.025, /* Physical joint viscous damping (Nm*s/rad) */
        .obj_stiffness    = stiffness,
        .obj_damping      = 20.0,
        .friction_coeff   = mu_s,
        .base_gravity     = 1.5,
        .slip_vel         = 0.0,
        .slip_disp        = 0.0,
        .max_compression  = init_comp
    };

    double peak_torque = 0.0;
    for (int tick = 0; tick < 3000; tick++) {
        /* Inject step load (+2.0 N) + 3 Hz gait oscillation (+0.8 N) at t = 0.5 s */
        double perturb = (tick >= 500)
            ? (2.0 + 0.8 * sin(2.0 * 3.141592653589793 * 3.0 * (tick * 0.001)))
            : 0.0;

        /* Invoke production kernel directly (rotational + translational anti-crush) */
        double cmd_torque = fluxmesh_slip_torque_step(
            &ctrl, topo, vecs, nodes, cells, NUM_PLANT_SENSORS, base_torque
        );

        if (cmd_torque > peak_torque) peak_torque = cmd_torque;
        step_gravity_plant(&plant, cmd_torque, perturb, 0.001, vecs);
    }

    double comp_mm = plant.max_compression * 1000.0;
    double slip_mm = plant.slip_disp * 1000.0;

    /* Physical minimum deformation required to hold peak load (4.3 N): x_min = F_peak / (mu * k)
     * Dynamic safety margin (1.85x) accounts for inertial braking force + 3 Hz gait overshoot */
    double min_phys_mm      = (4.3 / (mu_s * stiffness)) * 1000.0;
    double safe_crush_limit = fmax(nominal_crush_mm, min_phys_mm * 1.85);

    const char *verdict = "PASS (STABLE)";
    if (slip_mm > 15.0) {
        verdict = "FAIL (DROPPED)";
    } else if (comp_mm > safe_crush_limit) {
        verdict = "WARN (CRUSHED)";
    }

    printf("[PROD-KERNEL] mu=%.2f | k=%6.0f | PeakTrq=%.2fNm | Slip=%5.1fmm | Crush=%5.2f/%5.1fmm -> [%s]\n",
           mu_s, stiffness, peak_torque, slip_mm, comp_mm, safe_crush_limit, verdict);
}

int main(void) {
    printf("=== Production Kernel (fluxmesh_slip_torque.h) + Nonlinear Plant Sweep ===\n");
    double mu_list[]    = {0.20, 0.35, 0.55};
    double k_list[]     = {800.0, 5000.0, 18000.0};
    double crush_list[] = {16.0, 3.0, 1.0};
    double gain_list[]  = {0.65, 1.40, 1.85};

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            run_gravity_slip_sweep(mu_list[i], k_list[j], crush_list[j], gain_list[j]);
        }
    }
    return 0;
}

/* !gcc -O3 -std=c11 -Wall -Wextra -Idescending test_gravity_slip.c -lm -o test_gravity_slip && ./test_gravity_slip */
