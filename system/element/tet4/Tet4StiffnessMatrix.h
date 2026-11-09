// Tet4StiffnessMatrix.h
/**
 * This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
 * If a copy of the MPL was not distributed with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2025 NovaFEA. All rights reserved.
 * Author: Xiaotong Wang (or NovaFEA Team)
 */
#pragma once

#include <entt/entt.hpp>
#include <Eigen/Dense>

/**
 * @brief Compute linear Tet4 element stiffness matrix (constant strain).
 * @param registry EnTT registry (expects Position + Connectivity on element)
 * @param element_entity element handle
 * @param D material matrix (6x6, Voigt order: xx,yy,zz,xy,yz,xz)
 * @param Ke_out output stiffness matrix (12x12)
 */
void compute_tet4_stiffness_matrix(
    entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::MatrixXd& Ke_out
);

/**
 * @brief Low-level Tet4 stiffness routine �?pure C interface, no Eigen dependency.
 * @param coords Node coordinates array [x0,y0,z0, x1,y1,z1, x2,y2,z2, x3,y3,z3].
 * @param D Material matrix (6x6, column-major �?i.e. Eigen::Matrix::data() layout).
 * @param Ke Output stiffness matrix (flattened 12x12, row-major).
 * @return Element volume (detJ / 6).
 */
double compute_tet4_stiffness(
    const double* coords,
    const double* D,
    double* Ke
);

/**
 * @brief Post-process: compute Tet4 element stress and strain from nodal displacement.
 * @details Linear (constant-strain) tetrahedron: analytic shape function gradients
 *          from the reference configuration, single evaluation point. Voigt order
 *          matches the internal convention: xx, yy, zz, xy, yz, xz (engineering shear).
 * @param registry EnTT registry (expects Connectivity on element, Displacement
 *                 and InitialPosition on nodes; falls back to Position when
 *                 InitialPosition has not been initialized)
 * @param element_entity element handle
 * @param D material matrix (6x6, Voigt order: xx,yy,zz,xy,yz,xz)
 * @param stress_out output stress vector (6)
 * @param strain_out output strain vector (6)
 * @param evol optional output: tetrahedron volume |6V|/6 (Abaqus EVOL), may be nullptr
 * @return true on success, false on missing components / degenerate volume
 */
bool compute_tet4_stress_strain(
    const entt::registry& registry,
    entt::entity element_entity,
    const Eigen::Matrix<double, 6, 6>& D,
    Eigen::Vector<double, 6>& stress_out,
    Eigen::Vector<double, 6>& strain_out,
    double* evol = nullptr
);

